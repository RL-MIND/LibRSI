"""Failure attribution: deterministic classification + LLM remedy summary.

Labels come from reward_info decomposition and tool-error structure (grade.py),
never from the model's self-report. The LLM only summarizes remedies from
bounded transcripts of already-classified failures.
"""
from collections import Counter
from pathlib import Path
import json

from common import digest, read_json, write_json
from controller.evidence_context import context as evidence_context
from modeling import client as model_client

from strategies.model_policy import FAILURE_TYPES
from evaluation.execution_diagnostics import behavioral_labels, execution_symptom

# These are the same policy invariants checked against observable tool state.
# They constrain candidate remedies; they are not newly inferred failure causes.
OBSERVED_CONSTRAINTS = {
    'airline.completed_refund_amount_contradiction': 'Use the newly recorded negative payment transactions for the observed reservation to report the actual refund. Compare payment history before and after the successful operation. Do not reuse an earlier quote or current search prices as the original paid amount. Correct prior estimates explicitly without inventing a reason for the discrepancy.', 
    'retail.refund_payment_precondition': 'Return refunds may go only to the original payment method or an existing gift card. Identify the original method from the observed order and allowed gift cards from the observed user. Explain an incompatible refund request and obtain confirmation of a permitted alternative before executing the return. Do not promise a later refund-method swap after the return is requested.',
    'airline.refund_denied_after_recorded_refund': 'Report the refund recorded by the successful cancellation tool accurately. Do not deny a refund when the same reservation has a newly recorded refund transaction. Distinguish observed execution results from policy eligibility and do not invent an additional compensation action.',
    'airline.passenger_count_unchanged': 'Preserve the number of passengers. Reject adding or removing passengers; user confirmation and human transfer do not authorize a passenger-count change. Only existing passenger details may be updated.',
    'airline.basic_economy_flights_immutable': 'Do not change flight segments of a basic-economy reservation. A cabin-only change has separate rules and must not be confused with changing flights.',
    'airline.bags_add_only': 'Do not reduce the total number of checked bags. User confirmation does not override this restriction.',
    'airline.baggage_allowance_and_billing': 'Compute nonfree_baggages=max(0,total_baggages-(membership_allowance+cabin_allowance)*passenger_count). Membership allowances are regular=0, silver=1, gold=2; cabin allowances are basic_economy=0, economy=1, business=2. Obtain missing facts before charging; do not treat a downstream insufficient balance error as proof a charge was required.',
    'retail.order_status_precondition': 'Use pending-order operations only on pending orders and delivered-order operations only on delivered orders. Obtain current order status; user confirmation cannot override the operation status precondition.',
}

SYSTEM = ('You are the failure-analysis component of an RSI loop. You receive '
          'machine-classified failure symptoms (NOT proven causes) with evidence excerpts from '
          'customer-service dialogues or static function-call predictions. Reply with ONLY a JSON object: '
          '{"summary": str, "remedies": [{"failure_type": str, "domain": str, '
          '"tools": [str], "evidence_refs": [str], "remedy": str}]}. '
          'Optionally add experiment to each remedy: {mechanism: str, alternative: str, '
          'surface: prompt_update|workflow_update|tool_update|context_update|verification_update|memory_update}. '
          'Mechanism and alternative are competing hypotheses, not facts. '
          'Cite the supplied case reference(s) for every remedy. References must '
          'match its domain and failure_type. Do not replace an observed policy '
          'invariant with a different rule such as confirmation. '
          'List every tool required by a remedy in tools, using only the supplied '
          'tool names for that domain. Use [] for conversational advice. Do not '
          'invent reversal or cancellation capabilities. Respect supplied policy. '
          'Keep unresolved_task unknown unless the supplied evidence establishes a cause. '
          'Only propose remedies for failure types with supplied excerpts; distinguish '
          'observations from hypotheses. Episodes can fail the evaluator or have '
          'verified learning-quality failures despite evaluator success. Read '
          'evaluator_resolved separately from learning_resolved; never rewrite the '
          'evaluator verdict. User acceptance or tool success does not prove quality. '
          'Insurance alone never establishes cancellation eligibility: check booking age, cabin, flight status and the actual covered reason. Never blame a reward contract just because a tool succeeded. Structured observations preserve facts omitted from the excerpt; distinguish user claims from tool facts. '
          'Partial transcripts omit context; '
          'do not infer that an action or acknowledgement never happened from its absence. '
          'Never mention task ids or answers.')


def _excerpt(episode_dir, max_chars=1200):
    try:
        sim = read_json(Path(episode_dir) / 'simulation.json')
    except (OSError, ValueError):
        try:
            static = read_json(Path(episode_dir) / 'static-generation.json')
            sim = {'messages': [*static['messages'], {'role': 'assistant', **static['response']} ]}
        except (OSError, ValueError, KeyError, TypeError):
            return ''
    texts = []
    messages = sim.get('messages') or []
    error_indices = [i for i, m in enumerate(messages)
                     if m.get('role') == 'tool' and m.get('error') in (True, 'True', 'true')]
    selected = sorted(set(range(max(0, len(messages)-6), len(messages))) |
                      {j for i in error_indices[:2] for j in (max(0, i-1), i)})
    header = '[Partial transcript; omitted text is not evidence of absence.]\n'
    if not selected or max_chars <= len(header):
        return ''
    budget = (max_chars - len(header)) // len(selected) - 1
    if budget <= 0:
        return header.rstrip()
    for index in selected:
        m = messages[index]
        role = m.get('role')
        content = m.get('content') or ''
        calls = m.get('tool_calls') or []
        call_names = json.dumps([{'name': c.get('name'), 'arguments': c.get('arguments')}
                                 for c in calls], ensure_ascii=False) if calls else ''
        prefix = f'[{index}] {role}: '
        body = str(content) + (' [tools: ' + call_names + ']' if call_names else '')
        available = max(0, budget - len(prefix))
        if len(body) > available:
            marker = ' [...omitted...] '
            keep = max(0, available - len(marker))
            head = (keep + 1) // 2
            tail = keep // 2
            body = body[:head] + marker + (body[-tail:] if tail else '')
            body = body[:available]
        texts.append((prefix + body)[:budget])
    return header + '\n'.join(texts)


def _domain_context(episode_dir):
    """Use the interface/policy actually supplied to this episode, not gold answers."""
    try:
        with (Path(episode_dir) / 'events.jsonl').open() as handle:
            # Ledger/review telemetry may precede the interface declaration.
            # Read the declared episode interface, never assume file order.
            start = next((event for line in handle if line.strip()
                          for event in [json.loads(line)]
                          if event.get('type') == 'episode_start'), {})
        sim = read_json(Path(episode_dir) / 'simulation.json')
    except (OSError, ValueError):
        try:
            return read_json(Path(episode_dir) / 'static-generation.json')['domain_context']
        except (OSError, ValueError, KeyError):
            # A bounded generation can terminate before static-generation.json
            # exists. Recover only the interface actually present in its input.
            from benchmarks.runtime import STATIC_POLICY
            from benchmarks.interface_evidence import recover
            observed = recover(episode_dir, STATIC_POLICY)
            return observed if observed is not None else {'policy': '', 'tools': {}}
    tools, parameters = {}, {}
    for tool in start.get('tools') or []:
        function = tool.get('function') or {}
        if function.get('name'):
            tools[function['name']] = function.get('description', '')[:400]
            if isinstance(function.get('parameters'), dict):
                # Tool names and short descriptions do not establish scope.
                # Preserve required arguments and local $ref definitions from
                # the exact declared interface, never from model prose.
                parameters[function['name']] = function['parameters']
    context = {'policy': sim.get('policy') or '', 'tools': tools}
    if parameters:
        context['tool_parameters'] = parameters
    return context


def _generate_batches(per_type, contexts, counts, generate, analysis_model):
    """Split only on capacity failure; keep stable references and whole cases.

    Each leaf sees complete policy/tool parameters for its domains. A single
    oversized case remains explicitly unresolved, with deterministic evidence
    retained by analyze(). Service/identity errors still propagate.
    """
    cases = [(label, item) for label, items in per_type.items() for item in items]
    batches, records, summaries, remedies, rejected = [], [], [], [], []

    def visit(items):
        domains = {item['domain'] for _, item in items}
        refs = {item['case_ref'] for _, item in items}
        lines = [f'failure counts (whole learning batch): {dict(counts)}']
        for label, item in items:
            lines.append(f"--- {label} ---\n[{item['case_ref']}] [{item['domain']}] evaluator_resolved={str(item['benchmark_resolved']).lower()}, learning_resolved=false\n{item['excerpt']}\nStructured observations: {json.dumps(item['structured_evidence'], ensure_ascii=False)}\nchecks: {item['detail']}")
        lines.append('Episode policy and available tools:\n' + json.dumps(
            {domain: context for domain, context in contexts.items() if domain in domains},
            ensure_ascii=False))
        payload = '\n'.join(lines)
        receipt = {'case_refs': sorted(refs), 'domains': sorted(domains),
                   'payload_sha256': digest(payload), 'model': analysis_model}
        batches.append(receipt)
        try:
            value, generated = generate(SYSTEM, payload,
                                        required=['summary', 'remedies'], model=analysis_model)
        except model_client.ContextTooLongError as exc:
            receipt.update(status='split' if len(items) > 1 else 'context_unresolved',
                           error=str(exc)[:500])
            if len(items) > 1:
                middle = len(items) // 2
                visit(items[:middle])
                visit(items[middle:])
            return
        except ValueError as exc:
            receipt.update(status='generation_failed', error=str(exc)[:500])
            records.extend(getattr(exc, 'records', []))
            return
        receipt['status'] = 'completed'
        records.extend(generated)
        summaries.append(str(value.get('summary', '')))
        for remedy in value.get('remedies', []):
            cited = remedy.get('evidence_refs') if isinstance(remedy, dict) else None
            if (not isinstance(cited, list) or not cited
                    or not all(isinstance(ref, str) and ref in refs for ref in cited)):
                rejected.append({'proposal': remedy,
                                 'reason': 'reference not supplied to this generation batch'})
            else:
                remedies.append(remedy)

    if cases:
        visit(cases)
    return ({'summary': '\n'.join(summaries), 'remedies': remedies},
            records, batches, rejected)


def _record_summaries(records):
    """Preserve failed generations without inventing request IDs or usage."""
    from infra import InspectionRequired
    summaries=[]
    for record in records:
        if not isinstance(record,dict):raise InspectionRequired('Invalid diagnosis generation record')
        if 'generation_failure' in record:
            summaries.append(dict(record))
        elif 'request_sha256' in record and 'usage' in record:
            summaries.append({'request_sha256':record['request_sha256'],'usage':record['usage']})
        else:raise InspectionRequired('Diagnosis generation record has unknown schema')
    return summaries


def analyze(results, output, client_model=None, max_episodes=8, analysis_backend='student', generate_summary=True):
    """Improve results: inspect benchmark failures and observed quality failures."""
    from learning.learning_feedback import learning_view
    if analysis_backend not in ('student', 'teacher'):
        raise ValueError('Unknown analysis backend')
    if analysis_backend == 'teacher':
        from harness.policy_review import teacher_structured
        def generate(system, payload, required, model):
            return teacher_structured(system, payload, required, attempts=1, model=model)
        analysis_model = client_model or model_client.DATA_MODEL
    else:
        generate = model_client.structured
        analysis_model = client_model or model_client.BASE_MODEL_NAME
    from modeling.generation_failure import adopted_diagnosis
    adopted = adopted_diagnosis(output, results)
    if adopted:
        def generate(*args, **kwargs):
            raise model_client.StructuredGenerationError('Previously exhausted diagnosis generation',
                [{'generation_failure': adopted}])
    results = [learning_view(r) for r in results]
    all_failed = [r for r in results if not r['resolved']]
    execution = [r for r in all_failed if r.get('error') or r.get('detail', {}).get('execution_error')
                 or set(r.get('failure_labels') or []) == {'user_simulator_tool_error'}]
    excluded = [r for r in all_failed if 'reward_contract_error' in (r.get('failure_labels') or [])]
    execution_symptoms = [r for r in all_failed if execution_symptom(r)]
    failed = []
    for row in all_failed:
        if row in excluded:
            continue
        if execution_symptom(row):
            labels = behavioral_labels(row)
            if labels:
                failed.append({**row, 'failure_labels': labels})
        elif row not in execution:
            failed.append(row)
    counts = Counter(lbl for r in failed for lbl in (r.get('failure_labels') or []))
    per_type = {}
    buckets = {}
    for r in failed:
        for label in (r.get('failure_labels') or ['unresolved_task']):
            buckets.setdefault((label, r['domain']), []).append(r)
    # Interleave model backends within each symptom/domain stratum. Otherwise
    # several student harness runs can consume both slots and hide the teacher
    # failures from the bounded attribution context entirely.
    for key, bucket in buckets.items():
        by_backend = {}
        for row in bucket:
            by_backend.setdefault(row.get('execution_backend', 'student'), []).append(row)
        buckets[key] = [group[depth] for depth in range(max(map(len, by_backend.values())))
                        for _, group in sorted(by_backend.items()) if depth < len(group)]
    # Round-robin over label/domain strata instead of taking the first tasks.
    selected = []
    for depth in range(2):
        for (label, domain), rows in sorted(buckets.items()):
            if depth < len(rows) and len(selected) < max_episodes:
                r = rows[depth]
                selected.append(r)
                per_type.setdefault(label, []).append(
                    {'case_ref': f'case_{len(selected)}', 'domain': domain, 'resolved': False,
                     'benchmark_resolved': r['benchmark_resolved'], 'excerpt': _excerpt(r.get('episode_dir', '')),
                     'detail': r.get('detail', {}), 'structured_evidence': evidence_context(r.get('episode_dir', ''))})
    from harness.interfaces import merge_contexts
    contexts = merge_contexts((row['domain'], row['task_id'],
                               _domain_context(row.get('episode_dir', ''))) for row in selected)
    if generate_summary:
        value, records, batches, batch_rejections = _generate_batches(per_type, contexts, counts, generate, analysis_model)
    else:
        value, records, batches, batch_rejections = {'summary':'Deterministic symptom classification; method-owned reflection follows.','remedies':[]}, [], [], []
    observed = Counter((r['domain'], e.get('symptom'), e.get('requestor'),
                        e.get('tool'), tuple(e.get('allowed_roles') or []))
                       for r in failed for e in r.get('detail', {}).get('failure_evidence', []))
    observed_summary = '; '.join(
        f'{domain}: {symptom}, requestor={role}, tool={tool}, allowed_roles={list(roles)}, occurrences={n}'
        for (domain, symptom, role, tool, roles), n in observed.items())
    remedies, rejected_remedies = [], []
    protected_cases = set()
    for i, row in enumerate(selected):
        ref = f'case_{i+1}'
        for observation in row.get('detail', {}).get('failure_evidence', []):
            rule = observation.get('symptom')
            if rule not in OBSERVED_CONSTRAINTS:
                continue
            protected_cases.add(ref)
            remedy_text = OBSERVED_CONSTRAINTS[rule]
            if rule == 'retail.order_status_precondition' and observation.get('facts', {}).get('preceding_status_transition'):
                remedy_text += (
                    ' A preceding successful operation changed this same order status. '
                    'Before the first state-changing action in a multi-action request, '
                    'check the documented resulting status against the prerequisites '
                    'of the remaining actions. Do not promise an incompatible sequence. '
                    'Explain the limitation and obtain confirmation of a permitted '
                    'choice before making an irreversible change. Track each actual '
                    'tool result; do not reuse the initial delivered or pending status '
                    'after an operation changes it. Do not invent an undo operation.')
            remedies.append({'failure_type': observation['failure_type'],
                             'domain': row['domain'], 'tools': [],
                             'evidence_refs': [ref], 'rule': rule,
                             'source': 'observed_policy_constraint',
                             'remedy': remedy_text,
                             'observation': observation})
    for remedy in value.get('remedies', []):
        if not isinstance(remedy, dict):
            continue
        domain = remedy.get('domain')
        tools = remedy.get('tools')
        refs = remedy.get('evidence_refs')
        eligible_refs = {item['case_ref'] for item in per_type.get(remedy.get('failure_type'), [])
                         if item['domain'] == domain}
        supported = (domain in contexts and isinstance(tools, list)
                     and all(isinstance(t, str) and t in contexts[domain]['tools'] for t in tools)
                     and isinstance(refs, list) and bool(refs)
                     and all(isinstance(ref, str) and ref in eligible_refs for ref in refs))
        if supported and isinstance(remedy.get('remedy'), str) and remedy['remedy'].strip():
            if any(ref in protected_cases for ref in refs):
                rejected_remedies.append({'proposal': remedy, 'reason': 'observed policy constraint takes precedence over free-form interpretation'})
            else:
                remedies.append({**remedy, 'source': 'llm_hypothesis'})
        else:
            rejected_remedies.append({'proposal': remedy, 'reason': 'invalid case/domain/label binding or unsupported tool references'})
    rejected_remedies.extend(batch_rejections)
    diagnosis = {'counts': dict(counts), 'per_type': {k: len(v) for k, v in per_type.items()},
                 'analysis_backend': analysis_backend, 'analysis_model': analysis_model,
                 'generation_batches': batches,
                 'generation_complete': all(b['status'] == 'completed' for b in batches if b['status'] != 'split'),
                 'evidence': [{'domain': r['domain'], 'task_id': r['task_id'],
                               'benchmark_resolved': r['benchmark_resolved'],
                               'execution_backend': r.get('execution_backend', 'student'),
                               'execution_harness_sha256': r.get('execution_harness_sha256'),
                               'learning_quality': r.get('learning_quality'),
                               'failure_labels': r.get('failure_labels') or ['unresolved_task'],
                               'observations': r.get('detail', {}).get('failure_evidence', []),
                               'episode_dir': r.get('episode_dir')}
                              for r in failed],
                 'execution_errors': [{'domain': r['domain'], 'task_id': r['task_id'],
                                       'error': r.get('error') or r.get('detail', {}).get('execution_error')
                                                or {'type': 'user_simulator_tool_error'}}
                                      for r in execution],
                 'execution_symptom_counts': dict(Counter(execution_symptom(r)['type']
                                                         for r in execution_symptoms)),
                 'execution_symptoms': [{'domain': r['domain'], 'task_id': r['task_id'],
                                         'symptom': execution_symptom(r),
                                         'timing': r.get('timing'),
                                         'benchmark_resolved': r['benchmark_resolved'],
                                         'episode_dir': r.get('episode_dir')}
                                        for r in execution_symptoms],
                 'summary': f'Observed failure counts: {dict(counts)}. ' + observed_summary,
                 'hypothesis_summary': value.get('summary', ''),
                 'remedies': remedies,
                 'rejected_remedies': rejected_remedies,
                 'diagnosis_cases': [{'case_ref': f'case_{i+1}', 'domain': row['domain'],
                                     'task_id': row['task_id'], 'episode_dir': row.get('episode_dir'),
                                     'structured_evidence': evidence_context(row.get('episode_dir', ''))}
                                    for i, row in enumerate(selected)],
                 'remedy_validation': 'case/domain/label binding and declared tools checked; semantic correctness remains a hypothesis',
                 'excluded_reward_contract_errors': len(excluded),
                 'label_semantics': 'observed_symptoms_not_proven_causes',
                 'llm_records': _record_summaries(records)}
    from controller.hypotheses import attach
    diagnosis = attach(diagnosis)
    write_json(output, diagnosis)
    return diagnosis
