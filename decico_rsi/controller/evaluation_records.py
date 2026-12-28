"""Immutable attempts for repeated evaluations of the same frozen request.

A successful complete evaluation can be reused after a controller restart.
Failures/partial runs retain their evidence and cost; new attempts never overwrite
old outcomes. Callers wanting another repeat must use another logical location
and paired seed (as the gate/confirmation/final runners already do).
"""
import time
from pathlib import Path

from common import digest, file_sha256, read_json, write_json
from infra import InfraError, InspectionRequired


def recorded_evaluation(rows, state, config, output, compute, on_reuse=None, task_cache=False):
    root = Path(output)
    if config.get('sealed_evaluation_recovery'):
        from controller.sealed_evaluation_recovery import recover
        inherited = recover(rows, state, config, root)
        if inherited is not None:
            if on_reuse is not None:on_reuse()
            return inherited
    root.mkdir(parents=True, exist_ok=True)
    # Deadlines are per-process monotonic values, not reproducible identities.
    # Do not cache deadline-limited preparation batches.
    deadline_limited = '_data_preparation_deadline' in config
    effective = {k: v for k, v in config.items() if k != '_data_preparation_deadline'}
    assets = None
    if state.get('harness'):
        from controller.state_assets import fingerprint
        assets = fingerprint(state)
    identity = digest({'rows': rows, 'state': state, 'assets': assets, 'config': effective})
    binding = root / 'evaluation-request.json'
    if binding.exists():
        if read_json(binding)['request_sha256'] != identity:
            raise InspectionRequired('Evaluation request changed at ' + str(root))
    else:
        write_json(binding, {'request_sha256': identity})
    pointer = root / 'evaluation-complete.json'
    if pointer.exists() and not deadline_limited:
        saved = read_json(pointer)
        path = root / saved['summary']
        if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != saved['sha256']:
            raise InspectionRequired('Evaluation result changed at ' + str(root))
        result = read_json(path)
        for relative, checksum in saved.get('evidence_sha256', {}).items():
            evidence = root / relative
            if not evidence.is_file() or file_sha256(evidence) != checksum:
                raise InspectionRequired('Evaluation evidence changed at ' + str(evidence))
        if on_reuse is not None:
            on_reuse()
        return result
    attempts = root / 'evaluation-attempts'
    attempts.mkdir(exist_ok=True)
    records = None
    if task_cache and not deadline_limited:
        from controller.evaluation_tasks import TaskRecords
        from controller.recovery_import import migrate
        migrate(root, rows, state, config, identity)
        records = TaskRecords(root, identity, rows, state, config)
        if config.get("gpu_pool_recovery"):
            from controller.gpu_pool_recovery import inherit
            inherit(records, rows, state, config)
        if config.get('completed_task_recovery'):
            from controller.completed_task_recovery import inherit_completed
            inherit_completed(records, rows, state, config)
    retries = int(config.get('infra_retries', 0)) if records is not None else 0
    if retries < 0:
        raise ValueError('infra_retries must be nonnegative')
    for retry in range(retries + 1):
        try:
            return _attempt(rows, state, config, root, attempts, identity, compute,
                            on_reuse, records, deadline_limited, retry)
        except InspectionRequired:
            raise
        except InfraError:
            if retry == retries:
                raise
            time.sleep(min(2 ** retry, 5))
            # Re-read hashes before the next dispatch; never rerun valid negatives.
            records = TaskRecords(root, identity, rows, state, config)


def _attempt(rows, state, config, root, attempts, identity, compute,
             on_reuse, records, deadline_limited, retry):
    pointer = root / 'evaluation-complete.json'
    index = 0
    while True:
        directory = attempts / f'{index:05d}'
        try:
            directory.mkdir()
            break
        except FileExistsError:
            index += 1
    receipt = {'request_sha256': identity, 'attempt': index, 'status': 'started',
               'started_at': time.time(), 'infra_retry': retry,
               'reused_tasks': len(records.results) if records is not None else 0}
    write_json(directory / 'attempt.json', receipt)
    try:
        if records is None:
            result = compute(rows, state, config, directory)
        else:
            result = compute(rows, state, config, directory, task_records=records)
    except BaseException as exc:
        write_json(directory / 'attempt.json', {**receipt, 'status': 'failed',
            'error_type': type(exc).__name__, 'error': str(exc), 'finished_at': time.time()})
        raise
    result = {**result, 'evaluation_attempt': str(directory.resolve()),
              'evaluation_request_sha256': identity}
    write_json(directory / 'summary.json', result)
    complete = result.get('complete') is True and not any(r.get('error') for r in result.get('results', []))
    write_json(directory / 'attempt.json', {**receipt, 'status': 'complete' if complete else 'partial',
                                           'finished_at': time.time()})
    if complete and not deadline_limited:
        # Outcome files bind detailed evidence; the full simulation remains in
        # this immutable attempt directory and is never overwritten on retry.
        evidence = {str(f.relative_to(root)): file_sha256(f) for f in directory.rglob('outcome.json')}
        if records is not None:
            evidence.update(records.evidence())
            if records.path.exists():
                evidence['evaluation-tasks.json'] = file_sha256(records.path)
        write_json(pointer, {'request_sha256': identity,
            'summary': str((directory / 'summary.json').relative_to(root)),
            'sha256': file_sha256(directory / 'summary.json'), 'evidence_sha256': evidence})
    return result
