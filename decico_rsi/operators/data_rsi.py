"""Prepare enough verified data for a mandatory training stage in this iteration."""
from pathlib import Path
import time

from common import (digest, is_validation_group, read_json, read_jsonl,
                    write_json, write_jsonl)
from learning.learning_feedback import learning_view
from strategies.model_policy import FAILURE_TYPES, qualify
from evaluation.execution_diagnostics import behavioral_labels


class DataPreparationPaused(RuntimeError):
    """Preparation cannot continue safely; preserve state for evidence review."""


class DataPreparationDeferred(DataPreparationPaused):
    """Bounded preparation finished without a trainable pool; yield the scheduler."""


def _record_failures(results, task_failures):
    for result in map(learning_view, results):
        if result['resolved'] or result.get('execution_status') == 'not_started':
            continue
        key = f"{result['domain']}|{result['task_id']}"
        for label in behavioral_labels(result):
            if label in FAILURE_TYPES:
                bucket = task_failures.setdefault(key, {})
                bucket[label] = bucket.get(label, 0) + 1


def _labels_for(row, task_failures):
    return sorted(task_failures.get(f"{row['domain']}|{row['task_id']}", {}))


def failure_coverage(samples, task_failures):
    """Distinguish observed symptoms from quality-verified repair examples."""
    verified = set(qualify(samples)['failure_types'])
    observed = {label for labels in task_failures.values()
                for label in labels if label in FAILURE_TYPES}
    return {'observed_failure_types': sorted(observed),
            'verified_failure_types': sorted(verified),
            'missing_verified_failure_types': sorted(observed - verified)}


def prioritize_rows(rows, task_failures, missing_types, attempts=None):
    """Spend bounded retries on missing repairs first, then least-tried tasks."""
    missing, attempts = set(missing_types), attempts or {}
    return sorted(rows, key=lambda row: (
        -len(set(_labels_for(row, task_failures)) & missing),
        not bool(_labels_for(row, task_failures)),
        attempts.get(f"{row['domain']}|{row['task_id']}", 0),
        row['domain'], str(row['task_id'])))


def readiness(samples, initial_ids, q, minimum_new, minimum_verified_train=None):
    result = qualify(samples, q['min_samples'], q['min_tasks'],
                     q['min_domains'], q['min_failure_types'])
    result['new_synthetic_samples'] = sum(
        s['sample_id'] not in initial_ids and s.get('origin') == 'synthetic'
        for s in samples)
    validation = sum(is_validation_group(s['split_group']) for s in samples)
    result['train_samples'] = len(samples) - validation
    result['validation_samples'] = validation
    deficits = {
        'samples': max(0, q['min_samples'] - result['samples']),
        'tasks': max(0, q['min_tasks'] - result['tasks']),
        'domains': max(0, q['min_domains'] - len(result['domains'])),
        'failure_types': max(0, q['min_failure_types'] - len(result['failure_types'])),
        'new_synthetic_samples': max(0, minimum_new - result['new_synthetic_samples']),
        'train_split': int(not result['train_samples']),
        'validation_split': int(not validation),
    }
    if minimum_verified_train is not None:
        # The pool is identity/quality checked before readiness in save().
        # Count train-side additions so validation-only progress cannot retrain
        # an unchanged training set. Organic and assisted examples both count.
        new_train = sum(s['sample_id'] not in initial_ids
                        and not is_validation_group(s['split_group'])
                        and s.get('verification', {}).get('resolved')
                        and s.get('split_role') == 'improve'
                        and bool(s.get('messages')) and bool(s.get('target'))
                        for s in samples)
        result['new_verified_train_samples'] = new_train
        result['generation_target'] = {'new_synthetic_samples': minimum_new,
                                      'shortfall': deficits['new_synthetic_samples'],
                                      'required_for_training': False}
        deficits['new_synthetic_samples'] = 0
        deficits['new_verified_train_samples'] = max(0, minimum_verified_train - new_train)
    result['deficits'] = deficits
    result['ready'] = not any(deficits.values())
    return result


def cycle_yield(before, after, previous, status):
    """Report distinct verified additions independently of bounded-view churn."""
    before_ids = {s['sample_id'] for s in before}
    before_groups = {s['split_group'] for s in before}
    added = [s for s in after if s['sample_id'] not in before_ids
             and (s.get('verification') or {}).get('resolved')
             and s.get('split_role') == 'improve' and s.get('messages') and s.get('target')]
    return {'new_samples': len(added),
            'new_verified_sample_ids': sorted(s['sample_id'] for s in added),
            'new_verified_train_samples': sum(not is_validation_group(s['split_group']) for s in added),
            'new_independent_task_groups': len({s['split_group'] for s in added} - before_groups),
            'library_net_change': len(after) - len(before),
            'snapshot_net_change': status['samples'] - previous['samples'],
            'count_basis': 'new distinct verified-library sample IDs after validation and content deduplication'}


def run(state, diagnosis, improve_rows, pool_path, config, output,
        task_failures=None, run_root=None, data_policy=None, qualification=None,
        on_progress=None, harness_policy=None):
    """Generate / solve / retry until ready. Caller MUST train the returned pool.

    output lives outside disposable iterations. Atomic progress contains the
    samples and real failure history together; resume preserves the original
    new-data target. A stalled preparation raises, never returns a thin pool.
    """
    if config.get('bfcl_only', {}).get('version') != 1:
        raise ValueError('DeciCo-RSI requires the BFCL profile')
    from benchmarks.bfcl_data import run as run_bfcl
    return run_bfcl(state, diagnosis, improve_rows, pool_path, config, output,
                    run_root=run_root, on_progress=on_progress, harness_policy=harness_policy)
