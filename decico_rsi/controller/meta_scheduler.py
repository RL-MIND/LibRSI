"""Meta axis (MetaRSI-v1 L3, once per term): revises the scheduler policy phi
from the completed term's ledger. The mutable surfaces are the scheduler
instance's own knobs — the LLM/bandit mix, the bandit hyperparameters, the
qualification thresholds, the gate confirmation depth, the budget — all held
in policy_state['scheduler'], all validated by the same Eq.27 contract.

Protected, by design and by being held OUTSIDE the scheduler slice: the sealed
evaluator, the McNemar alpha and the gains>regressions decision rule, the code
signature and the sandbox whitelist. The meta layer changes HOW the scheduler
decides, not WHAT it is permitted to decide.

Retain / rollback: a revised phi is installed tentatively for the next term.
A term run under phi' is worth keeping if the successor is a better improver —
measured by per-iteration net gain, which the layer cannot fake by lowering the
acceptance bar (alpha is protected). If phi' does not beat the term that
produced its snapshot, the snapshot is restored and the most recent
(meta + vertical) revisions are discarded.
"""
import copy
import json
from pathlib import Path

from common import digest, file_sha256, read_json, write_json
from modeling import client as model_client
from policy import MUTABLE, PolicyState, RevisionError

SYSTEM = (
    'You are the meta-scheduler of an RSI loop (MetaRSI L3, fires once per '
    'improvement term). You revise the SCHEDULER policy from how the term '
    'went: which operator sequences produced accepted gains, which operators '
    'wasted proposals (generated but never selected), how the budget was '
    'spent, and the bandit reward trajectory. You receive the current '
    'MUTABLE scheduler policy (the only fields you may change) and a term '
    'summary. Propose a CONTROLLED edit to the scheduler surface. Reply with '
    'ONLY a JSON object: {"target": "scheduler", "declared_mod": [{"field": '
    'str, "old": <current value, verbatim>, "new": <proposed value>}, ...], '
    '"rationale": str, "evidence_refs": [str, ...]}. Hard rules: change ONLY '
    'mutable scheduler fields; the declared `old` MUST equal the current '
    'value; never raise acceptance alpha or weaken the qualification floor '
    '(those are protected and not listed); prefer the smallest change that '
    'redirects budget toward operators that produced surviving gains and '
    'away from the largest waste. If the term was healthy and no systematic '
    'misallocation is visible, return an empty declared_mod.')


def revise(policy_state, term_summary, model, output_dir=None, config=None):
    """Return (new PolicyState or None, record). RevisionError propagates if
    the model's proposal fails the Eq.27 install (the snapshot stays live)."""
    from policy.state import apply_declared_mod
    from controller.assistance_protocol import scheduler_only
    from controller.rule_protocol import SCHEDULER_V2_FIELDS, validate_candidate
    fields = SCHEDULER_V2_FIELDS if scheduler_only(config or {}) else MUTABLE['scheduler']
    current = {k: policy_state.get('scheduler')[k] for k in fields}
    payload = json.dumps(
        {'current_mutable_policy': current,
         'mutable_fields': list(fields),
         'term_summary': term_summary}, ensure_ascii=False)
    def generate():
        value, records = model_client.structured(
            SYSTEM, payload,
            required=['target', 'declared_mod', 'rationale', 'evidence_refs'], model=model)
        return {'value': value, 'records': records}
    if scheduler_only(config or {}) and output_dir is not None:
        from controller.assistance_protocol import settings
        from controller.call_meter import CallMeter, activate
        directory = Path(output_dir).parent / 'meta-proposal'
        marker, result_path = directory / 'request.json', directory / 'result.json'
        signature = digest({'system': SYSTEM, 'payload': payload, 'model': model})
        if marker.exists():
            old = read_json(marker)
            if (old['request_sha256'] != signature or old.get('status') != 'completed' or
                    not result_path.is_file() or file_sha256(result_path) != old.get('result_sha256')):
                raise RevisionError('V2 meta proposal is interrupted or changed; do not reroll it')
            generated = read_json(result_path)
        else:
            limits = copy.deepcopy(settings(config)['session_budget'])
            limits['max_proposal_calls'] = min(limits['max_proposal_calls'], 3)
            write_json(marker, {'request_sha256': signature, 'status': 'started'})
            with activate(CallMeter(directory / 'calls.json', limits)):
                generated = generate()
            write_json(result_path, generated)
            write_json(marker, {'request_sha256': signature, 'status': 'completed',
                                'result_sha256': file_sha256(result_path)})
        value, records = generated['value'], generated['records']
    else:
        generated = generate()
        value, records = generated['value'], generated['records']
    if value.get('target') != 'scheduler':
        raise RevisionError(
            f'identity: meta returned target {value.get("target")!r}, '
            'expected \'scheduler\'')
    declared = value.get('declared_mod') or []
    if not declared:
        return None, {'target': 'scheduler', 'skipped': True,
                      'rationale': value.get('rationale'),
                      'llm_records': len(records)}
    if any(not isinstance(m, dict) or m.get('field') not in fields for m in declared):
        raise RevisionError('Meta proposal changed a field outside the sealed scheduler surface')
    new_doc = apply_declared_mod(policy_state.doc, 'scheduler', declared)
    if config is not None:
        new_doc = validate_candidate(policy_state.doc, new_doc, config)
    new_state = PolicyState(new_doc)
    record = {'target': 'scheduler', 'declared_mod': declared,
              'rationale': value.get('rationale'),
              'evidence_refs': value.get('evidence_refs'),
              'llm_records': len(records),
              'old_version': policy_state.version,
              'new_version': new_state.version,
              'old_digest': policy_state.digest,
              'new_digest': new_state.digest}
    record['cost'] = {
        'proposal_calls': len(records),
        'prompt_tokens': sum(r.get('usage', {}).get('prompt_tokens', 0) for r in records),
        'completion_tokens': sum(r.get('usage', {}).get('completion_tokens', 0) for r in records),
        'usage_complete': all('prompt_tokens' in r.get('usage', {}) and
                              'completion_tokens' in r.get('usage', {}) for r in records)}
    if output_dir is not None:
        write_json(output_dir, record)
    return new_state, record


def retain_or_rollback(current_state, snapshot_state, current_term_gain,
                       prior_term_gain, output_dir=None):
    """A revised scheduler lives only if the term run under it beats the term
    that produced the snapshot. Returns the surviving PolicyState + a decision
    record. If the prior baseline is unknown, keep (the first term).

    prior_term_gain is the net per-iteration gain of the term that ran under
    the snapshot; current_term_gain is the gain of the term run under the
    revised scheduler. Because alpha is protected, neither side can game the
    comparison by lowering the acceptance bar, so 'better' is meaningful.
    """
    decision = {'snapshot_version': snapshot_state.version,
                'current_version': current_state.version,
                'prior_term_gain': prior_term_gain,
                'current_term_gain': current_term_gain}
    if prior_term_gain is None:
        decision['decision'] = 'keep'
        decision['reason'] = 'first_term_baseline'
        winner = current_state
    elif current_term_gain <= prior_term_gain + 1e-9:
        decision['decision'] = 'rollback'
        decision['reason'] = ('revised scheduler did not improve the '
                              'per-iteration gain; restoring the snapshot')
        winner = snapshot_state
    else:
        decision['decision'] = 'keep'
        decision['reason'] = 'revised scheduler improved the per-iteration gain'
        winner = current_state
    if output_dir is not None:
        write_json(output_dir, decision)
    return winner, decision


def snapshot(policy_state):
    """A deep, restorable copy of the scheduler + operator policies together,
    so a rollback undoes a full term-boundary pass (both the vertical revisions
    and the meta revision) as one unit."""
    return PolicyState(copy.deepcopy(policy_state.doc))
