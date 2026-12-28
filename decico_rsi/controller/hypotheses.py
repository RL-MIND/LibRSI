"""Evidence-bound, falsifiable probe plans. Plans never become failure facts."""
from common import digest

SURFACES = {
    'prompt_update': 'instructions_extra', 'workflow_update': 'workflow_steps',
    'tool_update': 'tool_notes', 'context_update': 'context',
    'verification_update': 'verification', 'memory_update': 'memory',
}
FALLBACK = {'malformed_arguments': 'tool_update',
            'wrong_tool_selection': 'workflow_update',
            'policy_violation': 'workflow_update',
            'missing_communication': 'prompt_update',
            'conversation_derailment': 'context_update',
            'premature_done': 'verification_update',
            'unresolved_task': 'prompt_update'}


def attach(diagnosis):
    """Use already validated remedies; optional model explanations stay hypotheses.

    A generic fallback tests the remedy's utility, NOT its causal explanation.
    Each plan binds to the exact diagnosis evidence and supplied case references.
    """
    cases = {r['case_ref']: r for r in diagnosis.get('diagnosis_cases', [])}
    evidence_sha = digest(diagnosis.get('evidence', []))
    plans = []
    for remedy in diagnosis.get('remedies', []):
        refs = remedy.get('evidence_refs') or []
        domain = remedy.get('domain')
        if (not refs or not all(ref in cases and cases[ref]['domain'] == domain for ref in refs)
                or remedy.get('failure_type') not in FALLBACK):
            continue
        experiment = remedy.get('experiment') or {}
        if not isinstance(experiment, dict):
            experiment = {}
        surface = experiment.get('surface', FALLBACK[remedy['failure_type']])
        if not isinstance(surface, str) or surface not in SURFACES:
            continue
        mechanism = experiment.get('mechanism')
        alternative = experiment.get('alternative')
        has_mechanism = (isinstance(mechanism, str) and bool(mechanism.strip())
                         and isinstance(alternative, str) and bool(alternative.strip()))
        plan = {
            'schema_version': 1, 'domain': domain,
            'failure_type': remedy['failure_type'], 'case_refs': sorted(set(refs)),
            'evidence_sha256': evidence_sha, 'remedy': remedy['remedy'],
            'claim': mechanism if has_mechanism else 'The supplied remedy improves learning-quality task success.',
            'alternative': alternative if has_mechanism else 'The remedy has no benefit or causes regressions.',
            'claim_source': 'llm_hypothesis' if has_mechanism else 'remedy_utility_test',
            'intervention': {'operator': 'harness', 'surface': surface},
            'prediction': {'metric': 'learning_resolved', 'gains_min': 1, 'regressions_max': 0},
            'falsification': 'No paired gain or any paired regression fails this probe prediction.',
            'status': 'untested', 'production_accepted': False,
            'limitation': 'A utility probe does not establish a unique causal mechanism.',
        }
        plan['hypothesis_id'] = digest(plan)
        if plan not in plans:
            plans.append(plan)
    return {**diagnosis, 'testable_hypotheses': plans}


def judge(plan, baseline, candidate):
    """Matched improve-only learning-quality results; at least two seeds/task."""
    def vector(rows):
        out = {}
        for row in rows:
            if row.get('error') or row.get('split_role') != 'improve':
                raise ValueError('Probe needs complete improve-only outcomes')
            key = (row['domain'], str(row['task_id']), row['seed'])
            if row['seed'] is None or key in out or type(row['resolved']) is not bool:
                raise ValueError('Invalid or duplicate probe identity')
            out[key] = row['resolved']
        return out
    left, right = vector(baseline), vector(candidate)
    if not left or left.keys() != right.keys():
        raise ValueError('Probe arms are not exactly paired')
    counts = {}
    for domain, task, seed in left:
        if domain != plan['domain']:
            raise ValueError('Probe crosses hypothesis domain')
        counts[(domain, task)] = counts.get((domain, task), 0) + 1
    if len(set(counts.values())) != 1 or min(counts.values()) < 2:
        raise ValueError('Probe needs equal coverage and >=2 seeds per task')
    gains = sum(not left[k] and right[k] for k in left)
    regressions = sum(left[k] and not right[k] for k in left)
    return {'hypothesis_id': plan['hypothesis_id'], 'pairs': len(left),
            'gains': gains, 'regressions': regressions,
            'status': 'supported_on_probe' if gains > 0 and regressions == 0 else 'not_supported_on_probe',
            'production_accepted': False, 'causal_mechanism_established': False,
            'scope': 'exploratory improve-only paired observations'}
