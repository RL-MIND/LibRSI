"""Recompute recorded execution cost without adding nested summary totals twice.

Receipts for failed and unfinished work are retained. Unknown usage is identified
explicitly. Legacy reservations remain separate from actual observed usage.
"""
from pathlib import Path
import math
import warnings

from common import read_json, write_json


def _totals(costs):
    result = {}
    for cost in costs:
        for key, value in cost.items():
            if type(value) in (int, float):
                result[key] = result.get(key, 0) + value
    return result


def execution_cost(directory):
    root = Path(directory)
    total = dict(incomplete_episodes=0, episodes=0, reserved_episodes=0, calls=0, proposal_calls=0,
                 prompt_tokens=0, completion_tokens=0, reserved_unknown_prompt_tokens=0,
                 reserved_unknown_completion_tokens=0, logical_trainings=0,
                 process_launches=0, training_wall_seconds=0.0, train_steps=0,
                 unfinished_calls=0, unknown_prompt_usage_calls=0, unknown_completion_usage_calls=0, incomplete_training_receipts=0, unknown_training_wall_receipts=0)
    def charge_training(receipt):
        value = receipt.get('actual_wall_seconds')
        if type(value) in (int, float) and math.isfinite(value) and value >= 0:
            total['training_wall_seconds'] += value
        else:
            total['unknown_training_wall_receipts'] += 1

    meters, seen_episodes = [], set()
    excluded = {'inputs', 'snapshot', 'model-sessions', 'assistance', 'runtime'}

    def paths(pattern):
        return [p for p in root.rglob(pattern)
                if not any(part in excluded for part in p.relative_to(root).parts)]

    # Meter records are authoritative for all calls within their session.
    for path in paths('calls.json'):
        doc = read_json(path)
        if doc.get('schema_version') != 2 or 'calls' not in doc:
            continue
        meters.append(path.parent)
        for call in doc['calls'].values():
            total['calls'] += 1
            total['proposal_calls'] += call.get('role') not in ('execution', 'transfer')
            total['unfinished_calls'] += call.get('status') != 'complete'
            for key in ('prompt_tokens', 'completion_tokens'):
                actual = call.get('usage', {}).get(key)
                if actual is None:
                    total['unknown_' + ('prompt' if key == 'prompt_tokens' else 'completion') + '_usage_calls'] += 1
                    total['reserved_unknown_' + key] += call.get('reserved_' + key) or 0
                else:
                    total[key] += actual
    for path in paths('journal.json'):
        doc = read_json(path)
        if 'episodes' in doc and 'stages' in doc:
            total['reserved_episodes'] += doc['episodes']
    for path in paths('meta-dispatch.json'):
        total['reserved_episodes'] += read_json(path)['reserved_episodes']
    # Evaluate summaries point to physical episodes. The same cached episode
    # referenced by multiple summaries is charged once, including error rows.
    for path in paths('summary.json'):
        doc = read_json(path)
        rows = doc.get('results')
        if not isinstance(rows, list):
            continue
        metered = any(directory == path.parent or directory in path.parents for directory in meters)
        for index, row in enumerate(rows):
            identity = row.get('episode_dir') or str(path) + ':' + str(index)
            if identity in seen_episodes:
                continue
            seen_episodes.add(identity)
            total['episodes'] += 1
            if not metered:
                total['completion_tokens'] += int(row.get('output_tokens') or 0)
    # An interrupted batch has no comparable summary, but its completed and
    # failed physical episodes still consumed resources.
    for path in paths('outcome.json'):
        row = read_json(path)
        identity = row.get('episode_dir') or str(path.parent)
        if identity in seen_episodes:
            continue
        seen_episodes.add(identity)
        total['episodes'] += 1
        if not any(directory == path.parent or directory in path.parents for directory in meters):
            total['completion_tokens'] += int(row.get('output_tokens') or 0)
    for path in paths('execution-error.json'):
        if str(path.parent) not in seen_episodes:
            seen_episodes.add(str(path.parent))
            total['episodes'] += 1
            total['incomplete_episodes'] += 1
    # Every logical training has exactly one pre-dispatch marker. A restart or
    # failure never turns it back into a free attempt.
    for path in paths('train-process-started.json'):
        started = read_json(path)
        total['logical_trainings'] += 1
        total['process_launches'] += started.get('process_launches', 1)
        receipt = path.with_name('train-process.json')
        if receipt.exists():
            charge_training(read_json(receipt))
        else:
            total['incomplete_training_receipts'] += 1
    # Data-RSI retains its original operator. Its completed/failed subprocess
    # receipt is still charged even when no V2 Model reservation marker exists.
    for path in paths('train-process.json'):
        if path.with_name('train-process-started.json').exists():
            continue
        receipt = read_json(path)
        total['logical_trainings'] += 1
        total['process_launches'] += receipt.get('process_launches', 1)
        charge_training(receipt)
    for path in paths('result.json'):
        doc = read_json(path)
        if 'adapter' in doc and 'receipt' in doc and 'health' in doc:
            total['train_steps'] += doc['receipt'].get('optimizer_steps', 0)
    total.update(
        token_scope='Metered Student/Teacher calls plus unmetered episode completion counters; external simulator prompt usage is unavailable',
        gpu_seconds=None,
        gpu_seconds_note='Training subprocess wall time is reported separately; hardware GPU utilization is not measured',
        usage_complete=False)
    return total


def trial_costs(root, request):
    root = Path(root)
    entries = []
    for entry in request['branches']:
        directory = Path(entry['directory'])
        process = directory / 'process.json'
        entries.append({'replica': entry['replica'], 'arm': entry['arm'],
                        'process': read_json(process) if process.exists() else None,
                        'execution': execution_cost(directory / 'run')})
    result = {'branches': entries, 'meta_evaluation': execution_cost(root / 'meta-evaluation'),
              'inherited_snapshot_cost_charged_again': False,
              'failed_and_unfinished_receipts_included': True}
    result['recorded_totals'] = _totals([e['execution'] for e in entries] + [result['meta_evaluation']])
    write_json(root / 'cost-summary.json', result)
    return result


def campaign_costs(root):
    root = Path(root)
    generations = []
    for directory in sorted((root / 'generations').glob('*')):
        generations.append({'generation': directory.name, 'execution': execution_cost(directory / 'run'),
                            'process': read_json(directory / 'process.json')
                            if (directory / 'process.json').exists() else None,
                            'earlier_process_receipts': [read_json(p) for p in
                                sorted(directory.glob('process-resume-*.json'))]})
    trials = []
    for directory in sorted((root / 'trials').glob('*')):
        if (directory / 'request.json').exists():
            trials.append({'trial': directory.name, **trial_costs(directory, read_json(directory / 'request.json'))})
    result = {'production': generations, 'trials': trials,
              'trial_rounds_are_extra_cost': True, 'equal_compute_claim': False}
    result['recorded_totals'] = _totals([g['execution'] for g in generations] +
                                       [t['recorded_totals'] for t in trials])
    processes = [g['process'] for g in generations] + [p for g in generations for p in g['earlier_process_receipts']]
    processes += [b['process'] for t in trials for b in t['branches']]
    result['process_wall_seconds'] = sum(p.get('elapsed_seconds', 0) for p in processes if p)
    result['resource_wait_seconds'] = sum(p.get('resource_wait_seconds', 0) for p in processes if p)
    write_json(root / 'cost-summary.json', result)
    return result


def safe_report(path, compute):
    """Observability must never hide the primary execution outcome."""
    try:
        result = compute()
        write_json(path, result)
        return result
    except Exception as exc:
        warnings.warn(f'Cost report unavailable: {type(exc).__name__}: {exc}', RuntimeWarning)
        try:
            write_json(Path(path).with_name('cost-report-error.json'), {
                'error_type': type(exc).__name__, 'error': str(exc),
                'usage_complete': False, 'report_unavailable': True})
        except Exception:
            pass  # Even a broken reporting filesystem must not replace the root exception.
        return None
