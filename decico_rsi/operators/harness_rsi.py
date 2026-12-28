"""Harness operator: attribution + attempt-history driven improvement.

Replaces bandit surface sampling with derivation: the model reads the current
failure diagnosis AND the harness attempt ledger (harness/attempts.py) to
derive which surface to change and how. Guardrails:
  * evidence_refs must name failure types that actually occurred (nonzero in
    the diagnosis) — no free-floating "improvements";
  * deterministic fallback mapping when the derivation is malformed;
  * near-duplicate rejection against previously failed changes on the same
    surface (no re-rolling the dice) — this guard is a mutable policy field;
  * (unchanged) the BFCL task context and tool schemas belong to the
    environment and are never editable — only our wrapper layer is.

The proposal policy (the two system prompts, the surface roster, the
failure-type->surface fallback map, the rejection threshold, the near-duplicate
switch) is a mutable, signed object held in policy_state['harness']; a vertical
revision may rewrite any of them within the contract. The six surface NAMES
are a protected identity (the operator's declared write surfaces): a revision
may reorder them but not add or drop one.
"""
import copy
import json
from pathlib import Path
import httpx

from common import read_json, write_json
from harness import attempts as attempts_lib
from harness import manager
from modeling import client as model_client
from infra import InfraError

SUBOPERATORS = ['prompt_update', 'workflow_update', 'tool_update',
                'context_update', 'verification_update', 'memory_update']


class ProposalRejected(ValueError):
    """A proposal that failed validation inside the operator (schema,
    near-duplicate, ...). Carries the derivation so the attempt ledger can
    record WHICH direction was tried before it was rejected."""

    def __init__(self, message, derivation=None, proposal=None, feedback=None, cost=None):
        super().__init__(message)
        self.derivation = derivation or {}
        self.proposal = proposal
        self.feedback = feedback
        self.cost = cost or {}

# Deterministic fallback when the LLM derivation is malformed: the failure
# type with the highest count maps to its canonical surface, skipping
# (surface, target) combos that were already rejected twice. The map and the
# threshold are mutable policy fields; a revision may retarget how a failure
# type routes to a surface without touching operator code.
FALLBACK_MAP = {'malformed_arguments': 'tool_update',
                'premature_done': 'verification_update',
                'missing_communication': 'prompt_update',
                'policy_violation': 'workflow_update',
                'conversation_derailment': 'context_update',
                'wrong_tool_selection': 'workflow_update'}

_DERIVE_SYSTEM = (
    'You are the harness-strategy component of an RSI loop on a '
    'agent on BFCL function-call tasks. You receive (1) the failure diagnosis of '
    'the current agent and (2) the ledger of ALL previous harness attempts '
    'with their verdicts. Derive the ONE surface to change next. '
    'Reply with ONLY a JSON object: {"suboperator": one of '
    '"prompt_update|workflow_update|tool_update|context_update|'
    'verification_update|memory_update", "rationale": str, "evidence_refs": '
    '[failure types from the diagnosis that justify this choice]}. '
    'Rules: evidence_refs must come from the diagnosis failure counts; do '
    'NOT pick a (surface, target) combination the ledger shows as repeatedly '
    'rejected unless your rationale explicitly says what is different this '
    'time; never mention task ids or answers.')

_PROPOSE_SYSTEM = (
    'You are the harness-improvement component of an RSI loop on a '
    'agent on BFCL function-call tasks. You receive the current harness artifact, '
    'a failure diagnosis, the ledger of previous attempts, and ONE surface '
    'to change. Reply with ONLY a JSON object: {"hypothesis": str, '
    '"risks": str, "change": {...}}. '
    'Never encode task ids, answers, or task-specific content; the change '
    'must be generic agent guidance. Do NOT repeat a hypothesis the ledger '
    'shows as rejected — build on it or avoid it, and say which.')

_CHANGE_SCHEMAS = {
    'prompt_update': {'change': str},
    'workflow_update': {'change': list},
    'tool_update': {'change': dict},
    'context_update': {'change': (int, dict)},
    'verification_update': {'change': (bool, dict)},
    'memory_update': {'change': list},
}


def _unwrap_change(change, expected):
    """The proposal LLM tends to double-wrap (e.g. {"change": true} or
    {"verification": {"before_done": true}} inside "change"). Accept the raw
    typed value or any depth of single-key / "change" dict nesting. Returns
    None if unusable."""
    for _ in range(4):
        if isinstance(change, expected):
            return change
        if isinstance(change, dict):
            if 'change' in change:
                change = change['change']
                continue
            if len(change) == 1:
                change = next(iter(change.values()))
                continue
        return None
    return None


def _valid_context_change(change):
    if type(change) is int:
        return 1000 <= change <= 20000
    if not isinstance(change, dict) or not change:
        return False
    if not set(change) <= {'tool_output_chars', 'compact_tool_json', 'adaptive_tool_output'}:
        return False
    return (('tool_output_chars' not in change or
             (type(change['tool_output_chars']) is int and
              1000 <= change['tool_output_chars'] <= 20000)) and
            ('compact_tool_json' not in change or
             type(change['compact_tool_json']) is bool) and
            ('adaptive_tool_output' not in change or type(change['adaptive_tool_output']) is bool))


def derive_suboperator(diagnosis, attempts, model, harness_policy, domain_contexts=None):
    """(suboperator, derivation_record) from diagnosis + attempt ledger,
    under the harness proposal policy (prompt, fallback map, threshold)."""
    counts = diagnosis.get('counts') or {}
    nonzero = {k for k, v in counts.items() if v}
    derive_system = harness_policy['derive_system']
    payload = json.dumps(
        {'diagnosis': {'counts': counts, 'summary': diagnosis.get('summary'),
                       'remedies': diagnosis.get('remedies')},
         'attempt_ledger': attempts_lib.summarize_for_prompt(attempts),
         'immutable_domain_contexts': domain_contexts or {}},
        ensure_ascii=False)
    records = []
    try:
        value, records = model_client.structured(
            derive_system, payload,
            required=['suboperator', 'rationale', 'evidence_refs'],
            model=model)
        sub = value.get('suboperator')
        refs = [r for r in (value.get('evidence_refs') or []) if r in nonzero]
        if sub in harness_policy['suboperators'] and refs:
            return sub, {'source': 'llm', 'rationale': value.get('rationale'),
                         'evidence_refs': refs, 'llm_records': len(records)}
    except (ValueError, TypeError, KeyError):
        pass
    # Deterministic fallback: top failure type -> canonical surface (from the
    # policy's map), skipping combos the ledger shows as rejected >= threshold.
    fallback_map = harness_policy['fallback_map']
    threshold = harness_policy['reject_threshold']
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])
    for failure_type, _ in ordered:
        sub = fallback_map.get(failure_type)
        if sub and attempts_lib.rejection_count(attempts, sub,
                                                failure_type) < threshold:
            return sub, {'source': 'deterministic_fallback',
                         'evidence_refs': [failure_type],
                         'rationale': 'fallback: highest-count failure type '
                                      'with a not-yet-exhausted surface'}
    # Everything exhausted: rotate to the least-tried surface (with a
    # near-duplicate guard off, this just stops nothing being tried twice in a
    # row from being a hard stop when a revision chose to relax it).
    sub = min(harness_policy['suboperators'],
              key=lambda s: attempts_lib.rejection_count(attempts, s, None))
    return sub, {'source': 'deterministic_fallback', 'evidence_refs': [],
                 'rationale': 'fallback: least-rejected surface'}



def observed_domain_contexts(diagnosis):
    from controller.failure_analyzer import _domain_context
    from harness.interfaces import merge_contexts
    cases = []
    for row in diagnosis.get('evidence', []):
        if row.get('split_role', 'improve') != 'improve':
            raise ValueError('Harness diagnosis must be improve-only')
        domain = row.get('domain')
        if domain and row.get('episode_dir'):
            context = _domain_context(row['episode_dir'])
            if context['tools']:
                cases.append((domain, row.get('task_id', row['episode_dir']), context))
    return merge_contexts(cases)


def validate_mechanism(value, references, diagnosis=None):
    """Check V2 claims against an explicit improve-only reference index.

    This establishes citation/scope integrity, not the truth of a hypothesis.
    A mechanism with no resolvable evidence must not buy extra diagnostic work.
    """
    if not isinstance(value, dict):
        raise ValueError('mechanism must be an object')
    for field in ('target_failure', 'selected_hypothesis', 'expected_behavior', 'regression_risk'):
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise ValueError('Missing mechanism ' + field)
    counts = (diagnosis or {}).get('counts') or {}
    observed = (diagnosis or {}).get('v2_observed_failure_types') or []
    if diagnosis is not None and not counts.get(value['target_failure'], 0) and value['target_failure'] not in observed:
        raise ValueError('Mechanism target_failure must be observed in improve evidence')
    hypotheses = value.get('hypotheses')
    if not isinstance(hypotheses, list) or not 1 <= len(hypotheses) <= 4:
        raise ValueError('mechanism requires one to four hypotheses')
    ids = []
    for item in hypotheses:
        if not isinstance(item, dict):
            raise ValueError('Invalid mechanism hypothesis')
        for field in ('id', 'claim'):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError('Missing hypothesis ' + field)
        refs = item.get('evidence_refs')
        if (not isinstance(refs, list) or not refs or
                any(not isinstance(ref, str) or ref not in references for ref in refs)):
            raise ValueError('Hypotheses must cite resolvable improve evidence')
        ids.append(item['id'])
    if len(ids) != len(set(ids)) or value['selected_hypothesis'] not in ids:
        raise ValueError('Invalid or duplicate hypothesis identity')
    return copy.deepcopy(value)


def validate_proposal_shape(value, contexts, policy, *, references=None,
                            require_mechanism=False, diagnosis=None):
    surface = value.get('suboperator')
    if surface not in policy['suboperators'] or surface not in _CHANGE_SCHEMAS:
        raise ValueError('Unknown harness surface')
    domains = value.get('target_domains')
    if (not isinstance(domains, list) or not domains or
            any(not isinstance(d, str) or d not in contexts for d in domains) or
            len(set(domains)) != len(domains)):
        raise ValueError('Select unique observed target domains')
    if 'bfcl' in domains and surface == 'context_update':
        raise ValueError('BFCL static calls have no tool-output context to compact')
    change = _unwrap_change(value.get('change'), _CHANGE_SCHEMAS[surface]['change'])
    if change is None:
        raise ValueError('Wrong change structure')
    if surface == 'context_update' and not _valid_context_change(change):
        raise ValueError('Invalid context settings')
    if surface in ('workflow_update', 'memory_update') and not all(isinstance(x, str) for x in change):
        raise ValueError('Workflow/memory entries must be strings')
    if surface == 'tool_update' and (not change or
            not all(isinstance(k, str) and isinstance(v, str) for k, v in change.items()) or
            any(not set(change) <= set(contexts[d]['tools']) for d in domains)):
        raise ValueError('Tool names must exist in every selected domain')
    if surface == 'tool_update' and any(
            len(contexts[d].get('tool_variants', {}).get(name, [])) > 1
            for d in domains for name in change):
        raise ValueError('Ambiguous same-name BFCL signatures: use generic prompt/workflow guidance')
    if surface == 'verification_update' and type(change) is not bool:
        from harness.runtime_checks import validate_settings
        validate_settings(change)
        for domain in domains:
            if any(name not in contexts[domain]['tools'] for rule in change.get('tool_dependencies',[]) for name in rule.values()):
                raise ValueError('Workflow prerequisite references an unknown domain tool')
        if 'bfcl' in domains and change.get('tool_dependencies'):
            raise ValueError('BFCL has no executed tool history for prerequisite workflows')
    if require_mechanism:
        validate_mechanism(value.get('mechanism'), references or {}, diagnosis)
    return change


def domain_duplicate_history(attempts, target_domains):
    """Compare changed domain layers; retain unscoped legacy history conservatively.

    The same textual patch in disjoint domain overrides is a different
    intervention. A previous multi-domain patch still overlaps any of its
    domains, and missing scope is never treated as proof of disjointness.
    Call only from the fixed-3 scoped candidate path.
    """
    target_domains = set(target_domains)
    return [row for row in attempts if not row.get('target_domains')
            or target_domains.intersection(row['target_domains'])]


def propose(state, diagnosis, versions_dir, output_dir, attempts,
            harness_policy, precomputed=None, evidence_bundle=None,
            require_mechanism=False):
    """Derive the surface from attribution + ledger, then propose the change.

    Returns (candidate_state, info). The derivation is part of the journaled
    stage in rsi_loop, so it is idempotent across resumes. harness_policy is
    policy_state['harness'] (the operator's proposal policy).
    """
    versions_dir = Path(versions_dir)
    current_path = Path(state['harness'])
    artifact = read_json(current_path / 'artifact.json')
    # Use the policy and tool roster actually exposed to the failed learning
    # episodes. A tool-note key that is not in this roster would be a no-op.
    domain_contexts = observed_domain_contexts(diagnosis)
    if evidence_bundle is not None:
        # A revision may have repaired initial failures while introducing control
        # regressions. Retain the original observed interfaces for that session.
        from harness.interfaces import merge_contexts
        # Preserve all original signatures when local feedback changes which
        # cases failed; feedback must never overwrite a formerly seen schema.
        joined = []
        for label, contexts in [('initial', evidence_bundle.get('immutable_domain_contexts', {})),
                                ('current', domain_contexts)]:
            for domain, context in contexts.items():
                if domain == 'bfcl' and context.get('tool_variants'):
                    for name, variants in context['tool_variants'].items():
                        for variant in variants:
                            joined.append((domain, label + ':' + variant['sha256'], {
                                'policy': context['policy'], 'tools': {name: variant['description']},
                                'tool_parameters': {name: variant['parameters']}}))
                else:
                    joined.append((domain, label, context))
        domain_contexts = merge_contexts(joined)
    known_tools = {name for context in domain_contexts.values() for name in context['tools']}
    if precomputed is None:
        suboperator, derivation = derive_suboperator(diagnosis, attempts,
            model=state['model'], harness_policy=harness_policy, domain_contexts=domain_contexts)
    else:
        suboperator = precomputed['proposal']['suboperator']
        validate_proposal_shape(precomputed['proposal'], domain_contexts, harness_policy,
            references=(evidence_bundle or {}).get('references'),
            require_mechanism=require_mechanism, diagnosis=diagnosis)
        derivation = precomputed['derivation']
    counts = diagnosis.get('counts') or {}
    payload = json.dumps(
        {'current_artifact': artifact,
         'diagnosis': {'counts': counts, 'summary': diagnosis.get('summary'),
                       'remedies': diagnosis.get('remedies')},
         'attempt_ledger': attempts_lib.summarize_for_prompt(attempts),
         'immutable_domain_contexts': domain_contexts,
         'surface': suboperator,
         'derivation': {'rationale': derivation.get('rationale'),
                        'evidence_refs': derivation.get('evidence_refs')},
         'change_schema': {k: str(v)
                           for k, v in _CHANGE_SCHEMAS[suboperator].items()}},
        ensure_ascii=False)
    if suboperator == 'tool_update' and not known_tools:
        raise ProposalRejected('Tool update requires an observed tool roster',
                               derivation={**derivation, 'suboperator': suboperator})
    examples = {
        'prompt_update': 'One generic guidance string',
        'workflow_update': ['One generic workflow step', 'Another generic step'],
        'tool_update': {(sorted(known_tools)[0] if known_tools else 'unavailable'): 'One generic usage note'},
        'context_update': {'compact_tool_json': True},
        'verification_update': True,
        'memory_update': ['One generic lesson'],
    }
    format_rule = (
        ' Output only target_domains, hypothesis, risks, and change. The change value itself '
        'must follow change_schema; response_example shows one valid shape. Do not include '
        'artifact field names or modify additional surfaces. Workflow/memory '
        'lists contain plain strings, never condition/check/action objects. '
        'Observed policy constraints override speculative remedies; do not '
        'invent capabilities or treat a diagnosis hypothesis as proven policy. '
        'Keep every constraint scoped to the exact operation documented in '
        'the policy: do not transfer return-refund restrictions to exchanges '
        'or payment requirements to receipt of refunds. A gift card receiving '
        'a return refund does not need a positive or sufficient balance; '
        'balance requirements for paying an amount do not apply to receiving '
        'money. Preserve these distinctions explicitly when giving guidance. '
        'Prefer guidance addressing the observed failure over new eligibility '
        'conditions. Workflow and verification text are reminders, not '
        'programmatically enforced checks; do not claim structural enforcement. '
        'For tool_update, change must map actual tool NAMES from the supplied '
        'roster directly to guidance strings, not name/precondition objects. '
        'Tool notes are advisory descriptions, not executable guards. '
        'When a requested operation is inapplicable, consider documented '
        'permitted alternatives that satisfy the user request before declining '
        'or transferring; never invent new operations. '
        'Use the attempt ledger rejection_feedback to correct the actual rejected '
        'clause, not merely rephrase its hypothesis. Never mandate a successful '
        'outcome such as a full refund independent of policy eligibility and '
        'observed tool results. Keep guidance short and conditional on the '
        'documented operation, eligibility, and actual execution result.')
    request = json.loads(payload)
    request['response_example'] = {'target_domains': list(domain_contexts)[:1],
                                   'hypothesis': 'Generic hypothesis',
                                   'risks': 'Generic risk',
                                   'change': examples[suboperator]}
    if suboperator == 'context_update':
        request['change_schema'] = {
            'change': 'An integer tool_output_chars in [1000, 20000], or a nonempty '
                      'object containing only tool_output_chars (same range) and/or '
                      'compact_tool_json (boolean). Omitted context keys stay unchanged.'}
        request['context_capabilities'] = {
            'compact_tool_json': 'Remove formatting whitespace outside strings from '
                                 'already visible valid JSON tool replies. Preserve '
                                 'all fields, number spellings, escapes and string contents. '
                                 'The original character limit is applied first; invalid '
                                 'or truncated JSON remains unchanged. This can reduce '
                                 'input size but does not guarantee task completion.'}
    request['scope_rule'] = ('target_domains must be a nonempty list drawn from immutable_domain_contexts. '
                             'The ENTIRE same change is installed separately in EVERY listed domain; '
                             'sentences are not automatically routed or split by domain. Every instruction '
                             'and named tool must be valid in each selected domain. Choose one domain for '
                             'domain-specific guidance; choose multiple only when the whole change applies '
                             'to all of them. Other domains will remain byte-identical.')
    format_attempts, records = [], []
    for repair in range(1 if precomputed is not None else 2):
        if precomputed is None:
            value, generated = model_client.structured(
                harness_policy['propose_system'] + format_rule,
                json.dumps(request, ensure_ascii=False),
                required=['hypothesis', 'risks', 'change', 'target_domains'], model=state['model'])
        else:
            value, generated = precomputed['proposal'], precomputed.get('records', [])
        records.extend(generated)
        change = _unwrap_change(value['change'], _CHANGE_SCHEMAS[suboperator]['change'])
        target_domains = value.get('target_domains')
        valid = (change is not None and isinstance(target_domains, list)
                 and bool(target_domains) and all(isinstance(d, str) and d in domain_contexts for d in target_domains)
                 and len(set(target_domains)) == len(target_domains))
        if suboperator == 'context_update':
            valid = valid and _valid_context_change(change)
        if suboperator in ('workflow_update', 'memory_update'):
            valid = valid and all(isinstance(item, str) for item in change)
        if suboperator == 'tool_update':
            valid = valid and all(isinstance(k, str) and isinstance(v, str)
                                  for k, v in change.items())
            valid = valid and bool(change) and all(
                set(change).issubset(domain_contexts[d]['tools']) for d in target_domains)
        format_attempts.append({'proposal': value, 'valid_shape': bool(valid)})
        if output_dir is not None:
            write_json(Path(str(output_dir) + '.format.json'), format_attempts)
        if valid:
            break
        request['format_repair'] = {
            'previous_proposal': value,
            'error': 'Wrong change structure. Rewrite only the selected surface '
                     'using the exact response_example type; do not add other fields. '
                     'Include valid target_domains. Tool keys must exist in every target domain.'}
    else:
        raise ProposalRejected(
            f'Invalid {suboperator} change after two bounded format attempts',
            derivation={**derivation, 'suboperator': suboperator}, proposal=value)
    change_text = (json.dumps(change, ensure_ascii=False, sort_keys=True)
                   if not isinstance(change, str) else change)
    duplicate_history = (domain_duplicate_history(attempts, target_domains)
                         if (evidence_bundle or {}).get('fixed3_focus') else attempts)
    if harness_policy.get('near_duplicate', True) \
            and attempts_lib.is_near_duplicate(duplicate_history, suboperator, change_text):
        raise ProposalRejected(
            f'proposal on {suboperator} is a near-duplicate of a previously '
            'rejected attempt; refusing to re-roll',
            derivation={**derivation, 'suboperator': suboperator},
            proposal=value)
    candidate = copy.deepcopy(artifact)
    for domain in target_domains:
        layer = manager.for_domain(artifact, domain)
        if suboperator == 'prompt_update':
            layer['instructions_extra'] = change
        elif suboperator == 'workflow_update':
            layer['workflow_steps'] = [str(s) for s in change][:10]
        elif suboperator == 'tool_update':
            layer['tool_notes'].update({str(k): str(v) for k, v in change.items()})
        elif suboperator == 'context_update':
            if isinstance(change, dict):
                layer['context'].update(change)
            else:
                layer['context']['tool_output_chars'] = change
        elif suboperator == 'verification_update':
            if isinstance(change, dict):
                layer['verification'].update(change)
            else:
                layer['verification']['before_done'] = change
        elif suboperator == 'memory_update':
            entries = layer['memory']['entries']
            entries.extend(str(e) for e in change)
            layer['memory']['entries'] = entries[-8:]
        candidate.setdefault('domain_overrides', {})[domain] = layer
    derivation = {**derivation, 'target_domains': target_domains}
    # Review the complete candidate, including inherited text, before saving
    # a version or spending a paired execution budget. No execution answers
    # enter this policy-consistency screening.
    from harness.policy_review import review, teacher_structured, rejection_feedback
    try:
        semantic_review = review(candidate, domain_contexts, teacher_structured,
                                 model_client.DATA_MODEL,
                                 **({'format_repairs': True} if (evidence_bundle or {}).get(
                                     'fixed3_policy_review_format_repairs') == 1 else {}))
    except (model_client.ServiceIdentityError, httpx.HTTPError, OSError) as exc:
        raise InfraError(f'harness policy review service failure: {exc!r}') from exc
    except (model_client.StructuredGenerationError, model_client.ContextTooLongError) as exc:
        semantic_review = {'approved': False, 'status': 'review_failed',
                           'error': str(exc), 'records': getattr(exc, 'records', [])}
    if output_dir is not None:
        write_json(Path(str(output_dir) + '.policy-review.json'), semantic_review)
    policy_cost = {
        key: sum(int(r.get('usage', {}).get(key, 0) or 0)
                 for r in (semantic_review.get('records') or []))
        for key in ('prompt_tokens', 'completion_tokens')}
    if not semantic_review['approved']:
        raise ProposalRejected(
            'Candidate policy consistency was not established: ' +
            json.dumps(rejection_feedback(semantic_review), ensure_ascii=False),
            derivation={**derivation, 'suboperator': suboperator}, proposal=value,
            feedback=rejection_feedback(semantic_review), cost=policy_cost)
    try:
        existing_note_names = set(artifact['tool_notes'])
        for layer in artifact.get('domain_overrides', {}).values():
            existing_note_names.update(layer['tool_notes'])
        new_dir = manager.save_version(
            versions_dir, candidate, parent=str(current_path),
            known_tool_names=(known_tools | existing_note_names) if known_tools else None,
            proposal={'suboperator': suboperator, 'derivation': derivation,
                      'hypothesis': value.get('hypothesis'),
                      'risks': value.get('risks')})
    except ValueError as exc:
        raise ProposalRejected(
            str(exc), derivation={**derivation, 'suboperator': suboperator},
            proposal=value, cost=policy_cost) from exc
    # Precomputed V2 callers own proposal billing; policy review is a distinct
    # Teacher role and its observed usage is returned even for that path.
    info = {'records': len(records), 'policy_review': semantic_review,
            'format_attempts': format_attempts, 'proposal': value,
            'derivation': derivation, 'suboperator': suboperator,
            'change_text': change_text[:800],
            'policy_review_cost': policy_cost}
    if require_mechanism:
        info['mechanism'] = value['mechanism']
        info['evidence_sha256'] = (evidence_bundle or {}).get('evidence_sha256')
    if output_dir is not None:
        write_proposal = Path(output_dir)
        write_proposal.parent.mkdir(parents=True, exist_ok=True)
        write_json(write_proposal, info)
    return {**state, 'harness': str(new_dir)}, info
