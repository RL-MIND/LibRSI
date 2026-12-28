"""Descriptive Data-action evidence; sample counts never become trial counts.

Callers independently verify samples before supplying them. Novelty uses the
same cross-split content identity as the strict production pool, not provenance
IDs. Repeats, turns and variants retain their task-group dependencies.
"""
from common import digest, is_validation_group
from learning.pool_dedup import content_key


def task_key(row):
    return row['domain'], str(row['task_id'])


def group_key(row):
    return str(row.get('split_group') or row.get('group_id') or
               digest([row['domain'], str(row['task_id'])]))


def sample_binding(sample):
    """Bind credit to the retained execution, not a reusable sample/content ID.

Solver assistance metadata identifies the actual arm/episode/seed; the full
sample digest also binds BFCL's independently verified execution proof without
altering its strict training sample schema.
"""
    return {'sample_id': sample['sample_id'], 'sample_sha256': digest(sample),
            'content_sha256': content_key(sample, cross_split=True),
            'execution_arm': (sample.get('assistance') or {}).get('arm')}


def _valid(sample):
    return bool((sample.get('verification') or {}).get('resolved') is True
                and sample.get('split_role') == 'improve'
                and sample.get('messages') and sample.get('target'))


def _coverage(samples):
    return {
        'task_groups': {s['split_group'] for s in samples},
        'tasks': {str(task_key(s['task'])) for s in samples},
        'domains': {s['task']['domain'] for s in samples},
        'failure_types': {label for s in samples for label in s.get('failure_labels', [])},
        'train_groups': {s['split_group'] for s in samples if not is_validation_group(s['split_group'])},
        'validation_groups': {s['split_group'] for s in samples if is_validation_group(s['split_group'])},
    }


def summarize(samples, targets, existing_samples, outcomes=(), *, complete):
    """Return novel verified targets and one stable descriptive measurement.

valid_rate is over judgeable target episodes, not extracted assistant turns.
new_sample_count is content yield, not independent Bernoulli observations.
"""
    target_keys = {task_key(row) for row in targets}
    baseline = [s for s in existing_samples if _valid(s)]
    ids = {s['sample_id'] for s in baseline}
    contents = {content_key(s, cross_split=True) for s in baseline}
    eligible = [s for s in samples if task_key(s['task']) in target_keys and _valid(s)]
    fresh, duplicates = [], []
    for sample in eligible:
        content = content_key(sample, cross_split=True)
        if sample['sample_id'] in ids or content in contents:
            duplicates.append(sample['sample_id'])
        else:
            fresh.append(sample)
            ids.add(sample['sample_id'])
            contents.add(content)
    target_outcomes = [row for row in outcomes if task_key(row) in target_keys]
    judged = [row for row in target_outcomes if row.get('judgeable') is True]
    valid = sum(row.get('admissible') is True for row in judged)
    before, after = _coverage(baseline), _coverage(baseline + fresh)
    coverage = {name: sorted(after[name] - before[name]) for name in before}
    payload = {
        'schema_version': 1, 'scope': 'learning_only',
        'success_definition': 'at_least_one_new_independently_verified_deduplicated_target_sample',
        'local_success': bool(fresh) if complete else None,
        'formal_gain': None, 'formal_accepted': None,
        'complete': bool(complete), 'bernoulli_observations': 1 if complete else 0,
        'target_count': len(targets), 'target_episode_count': len(target_outcomes),
        'judgeable_target_count': len(judged), 'admissible_target_count': valid,
        'invalid_target_count': len(judged) - valid,
        'valid_rate': valid / len(judged) if judged else None,
        'valid_rate_unit': 'judgeable_target_episode',
        'verified_sample_count': len(eligible), 'new_sample_count': len(fresh),
        'new_sample_ids': [s['sample_id'] for s in fresh],
        'new_sample_bindings': [sample_binding(s) for s in fresh],
        'duplicate_sample_count': len(duplicates), 'duplicate_sample_ids': duplicates,
        'duplicate_rate': len(duplicates) / len(eligible) if eligible else None,
        'coverage_gain': {name: len(values) for name, values in coverage.items()},
        'new_coverage': coverage,
        'dependency_groups': sorted({group_key(row) for row in targets}),
        'independent_observations_claimed': False,
        'note': 'One selected logical action receives at most one label; episodes, turns, variants and coverage are descriptive evidence.',
    }
    return fresh, payload


def learning_context(state, config, samples, *, targets=(), probe=None,
                     source_history=(), attempt_index=0, domain=None):
    """Only pre-dispatch observations; unknown capability remains missing."""
    fields = ('student_success_rate', 'control_success_rate', 'data_train_groups',
              'data_validation_groups', 'data_domain_count', 'data_failure_type_count',
              'model_generation', 'harness_generation', 'data_version', 'outer_iteration',
              'attempt_index', 'student_attempts', 'teacher_attempts', 'temporary_harness_attempts',
              'previous_local_gain', 'previous_control_regression_rate',
              'previous_training_healthy', 'remaining_budget_fraction')
    runtime = config.get('_bayesian_runtime_context') or {}
    result = {name: runtime.get(name) for name in fields}
    coverage = _coverage([s for s in samples if _valid(s)])
    result.update(data_train_groups=len(coverage['train_groups']),
                  data_validation_groups=len(coverage['validation_groups']),
                  data_domain_count=len(coverage['domains']),
                  data_failure_type_count=len(coverage['failure_types']),
                  data_version=state.get('data_version'), attempt_index=attempt_index,
                  student_attempts=sum(a in ('student_initial', 'student_retry') for a in source_history),
                  teacher_attempts=sum(a in ('teacher', 'teacher_sample') for a in source_history),
                  temporary_harness_attempts=source_history.count('temporary_harness'))
    result['domain'] = domain or runtime.get('domain')
    if probe is not None and probe.get('complete'):
        target_keys = {task_key(row) for row in targets}
        for key, selected in (('student_success_rate', True), ('control_success_rate', False)):
            outcomes = [r for r in probe['raw'] if (task_key(r) in target_keys) == selected
                        and not r.get('error') and type(r.get('resolved')) is bool]
            if outcomes:
                result[key] = sum(r['resolved'] for r in outcomes) / len(outcomes)
    return result
