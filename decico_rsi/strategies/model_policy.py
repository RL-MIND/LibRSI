"""Training qualification over verified learning samples and observed symptoms.

An unresolved task is an observed failure, not a claim about its root cause.
Execution/infrastructure failures are deliberately excluded from this taxonomy.
"""

from benchmarks.bfcl_diagnostics import FAILURE_TYPES as BFCL_FAILURE_TYPES

FAILURE_TYPES = ('wrong_tool_selection', 'malformed_arguments', 'policy_violation',
                 'missing_communication', 'conversation_derailment', 'premature_done',
                 'unresolved_task') + BFCL_FAILURE_TYPES


def qualify(samples, minimum=200, min_tasks=20, min_domains=2, min_failures=2):
    valid = []
    for sample in samples:
        verification = sample.get('verification') or {}
        if not verification.get('resolved'):
            continue
        if sample.get('split_role') != 'improve':
            continue
        if not sample.get('messages') or not sample.get('target'):
            continue
        valid.append(sample)
    tasks = {(s['task']['domain'], s['task']['task_id']) for s in valid}
    domains = {domain for domain, _ in tasks}
    failures = {label for s in valid for label in (s.get('failure_labels') or [])
                if label in FAILURE_TYPES}
    return {'qualified': len(valid) >= minimum and len(tasks) >= min_tasks
            and len(domains) >= min_domains and len(failures) >= min_failures,
            'samples': len(valid), 'tasks': len(tasks), 'domains': sorted(domains),
            'failure_types': sorted(failures),
            'thresholds': {'min_samples': minimum, 'min_tasks': min_tasks,
                           'min_domains': min_domains, 'min_failure_types': min_failures}}
