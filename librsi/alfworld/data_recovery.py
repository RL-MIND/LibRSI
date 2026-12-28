"""Conservative recovery of first-round DeciCo collection, before training."""
import copy
import shutil
import time
from pathlib import Path

from .io import read, write, sha256, digest
from .learning_samples import episode


class DataRecovery:
    def __init__(self, output, binding, state, reuse, rows):
        self.output = Path(output)
        old = read(self.output / 'run.json')
        if {k: v for k, v in old.items() if k != 'source_sha256'} != {
                k: v for k, v in binding.items() if k != 'source_sha256'}:
            raise ValueError('Data recovery run binding changed')
        # Only recovery/dispatch plumbing may change. Execution and sample proofs stay frozen.
        allowed = {'librsi/alfworld/' + n + '.py' for n in
                   ('learning', 'decico', '__main__', 'data_recovery', 'learning_backend')}
        allowed.add('decico_rsi/modeling/train.py')
        changed = {k for k in old['source_sha256'].keys() | binding['source_sha256'].keys()
                   if old['source_sha256'].get(k) != binding['source_sha256'].get(k)}
        if changed - allowed:
            raise ValueError('Data recovery execution source changed: ' + str(sorted(changed - allowed)))
        summary = read(self.output / 'summary.json')
        self.costs = read(self.output / 'costs.json')
        self.training_pending = self.costs['training_runs'] == 1
        if (summary['status'] != 'aborted' or summary['costs'] != self.costs
                or summary['last_committed_state'] != state or read(self.output / 'state.json') != state
                or self.costs['training_runs'] not in (0, 1) or self.costs['proposal_calls'] or self.costs['evaluated_episodes']
                or (self.output / 'events.json').exists()
                or sorted(p.name for p in self.output.glob('round-*')) != ['round-000']):
            raise ValueError('Recovery requires uncommitted first-round data collection without training')
        root = self.output / 'round-000'
        if set(p.name for p in root.iterdir()) != {'operator.json', 'decico'}:
            raise ValueError('Recovery refuses an already evaluated or committed round')
        data = root / 'decico'
        expected_data = {'plan.json', 'correction'}
        if self.training_pending:
            expected_data |= {'pool.jsonl', 'summary.json', 'training'}
            training = data / 'training'
            expected_training = {'effective-data-qualification.json', 'storage-preflight.json',
                'sample-diagnostics.json', 'training.log', 'invocation.json', 'architecture.json',
                'effective-contract.json', 'device-status.json'}
            if (training / 'adapter').is_dir() and not any((training / 'adapter').iterdir()):
                expected_training.add('adapter')
            if ({p.name for p in training.iterdir()} != expected_training
                    or read(training / 'device-status.json').get('stage') != 'waiting_for_gpu'
                    or 'TrainingDeviceError: GPU memory wait exhausted' not in (training / 'training.log').read_text()
                    or read(training / 'invocation.json')['pool_sha256'] != sha256(data / 'pool.jsonl')
                    or self.costs['training_seconds'] != 0):
                raise ValueError('Training recovery requires a proven failure before weight loading')
        if set(p.name for p in data.iterdir()) != expected_data:
            raise ValueError('Recovery refuses a saved pool or an existing training attempt')
        expected, receipt = reuse.cached['audit-initial']
        audit = self.output / 'audit-initial'
        if (read(audit / 'summary.json') != expected or read(audit / 'reuse.json') != receipt
                or read(audit / 'binding.json') != receipt['binding']):
            raise ValueError('Recovery audit evidence changed')
        allowed_rows = {r['task_id']: r for r in rows}
        self.completed, self.pending, self.used = {}, {}, set()
        totals = {k: 0 for k in ('model_calls', 'input_tokens', 'output_tokens', 'environment_steps')}
        usage_complete = True
        for task in (data / 'correction').iterdir():
            if task.name not in allowed_rows or any(not p.name.startswith('attempt-') for p in task.iterdir()):
                raise ValueError('Recovery encountered an unexpected correction task')
            for attempt in task.iterdir():
                decision = read(attempt / 'decision.json')
                if decision['task_id'] != task.name:
                    raise ValueError('Recovery correction identity changed')
                if (attempt / 'result.json').exists():
                    result = read(attempt / 'result.json')
                    if any(result[k] != v for k, v in decision.items()):
                        raise ValueError('Recovery result disagrees with its decision')
                    trace, recorded = episode(allowed_rows[task.name], attempt / 'episode', result['resolved'])
                    action = decision['action']
                    teacher = binding['config']['teacher']['name']
                    if (recorded['seed'] != decision['seed'] or recorded['temperature'] != 0.7
                            or recorded['model'] != (teacher if action == 'teacher' else state['model'])
                            or recorded.get('failed_episode') != (None if action == 'student_retry' else decision['failure'])
                            or recorded.get('assistance') != (None if action == 'student_retry' else 'decico_temporary_harness')):
                        raise ValueError('Recovery episode binding changed')
                    outcome = trace['outcome']
                    for k in totals:
                        totals[k] += outcome[k]
                    usage_complete &= outcome['usage_complete']
                    self.completed[str(attempt)] = (decision, outcome)
                else:
                    # A Student handoff can fail before run_episode creates its directory.
                    if (decision['action'] in ('student_retry', 'temporary_harness')
                            and {p.relative_to(attempt).as_posix() for p in attempt.rglob('*') if p.is_file()}
                            == {'decision.json'}
                            and summary.get('error', {}).get('message') ==
                            'ALFWorld GPU handoff has missing keeper or unowned compute processes'):
                        retries = [p for p in self.output.glob('load-retry-*.json')
                                   if (attempt / 'decision.json').stat().st_mtime <= p.stat().st_mtime
                                   <= (self.output / 'summary.json').stat().st_mtime]
                        if not retries or any(read(p).get('stage') != 'before_generation' or read(p).get('error') !=
                                summary['error']['message'] for p in retries):
                            raise ValueError('Missing pre-dispatch handoff evidence')
                        self.pending[str(attempt)] = decision
                        continue
                    # This precise load failure occurs before any environment or model request.
                    log = attempt / 'teacher/model-workers/0/model.stderr.log'
                    trace = log.read_text().rsplit('Traceback (most recent call last):', 1)[-1] if log.is_file() else ''
                    load_failure = (trace.rstrip().endswith('ValueError: Model index lacks positive metadata.total_size')
                                    or ('model = load_single_gpu' in trace and 'caching_allocator_warmup' in trace
                                        and 'OutOfMemoryError: CUDA out of memory' in trace))
                    retry_files = list((attempt / 'teacher').glob('load-retry-*.json'))
                    for retry_file in retry_files:
                        record = read(retry_file)
                        if (record.get('stage') != 'before_generation' or not any(marker in record.get('error', '') for marker in
                                ('OutOfMemoryError: CUDA out of memory',
                                 'GPU handoff has missing keeper or unowned compute processes'))):
                            raise ValueError('Unrecognized load retry evidence')
                    expected_files = {'decision.json', 'teacher/model-workers/0/model.stderr.log'} | {
                        p.relative_to(attempt).as_posix() for p in retry_files}
                    if (decision['action'] != 'teacher' or not log.is_file()
                            or {p.relative_to(attempt).as_posix() for p in attempt.rglob('*') if p.is_file()}
                            != expected_files
                            or not load_failure):
                        raise ValueError('Incomplete attempt needs explicit reconciliation before recovery')
                    self.pending[str(attempt)] = decision
        if len(self.pending) != (0 if self.training_pending else 1) or not self.completed:
            raise ValueError('Recovery requires completed results and one pre-dispatch load or handoff failure')
        if (any(self.costs[k] != v for k, v in totals.items())
                or self.costs['sampled_episodes'] != len(self.completed)
                or self.costs['usage_complete'] != usage_complete):
            raise ValueError('Recovery costs disagree with completed episodes')
        self.binding = binding
        self.snapshot = {str(p.relative_to(self.output)): sha256(p)
                         for p in self.output.rglob('*') if p.is_file()}

    def archive(self):
        backup = self.output.parent / ('data-recovery-' + str(time.time_ns()))
        for name, expected in self.snapshot.items():
            path = self.output / name
            if sha256(path) != expected:
                raise ValueError('Recovery evidence changed during admission: ' + name)
            target = backup / 'before' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        write(backup / 'receipt.json', {'before_sha256': self.snapshot, 'resumed_binding': self.binding,
              'completed_attempts': sorted(self.completed), 'pre_dispatch_retry': sorted(self.pending),
              'restored_costs': self.costs})
        if self.training_pending:
            (self.output / 'round-000/decico/training').rename(backup / 'failed-training')
        self.receipt = backup / 'progress.json'
        self._flush()

    def _flush(self):
        write(self.receipt, {'reused_attempts': sorted(self.used), 'restored_costs': self.costs})

    def attempt(self, path, decision):
        name = str(path)
        if name in self.completed:
            saved, outcome = self.completed[name]
            if saved != decision or name in self.used:
                raise ValueError('Recovered DeciCo routing changed or attempt was reused twice')
            self.used.add(name)
            self._flush()
            return copy.deepcopy(outcome)
        if self.used != set(self.completed):
            raise ValueError('Cannot dispatch new work before recovering all completed attempts')
        if name in self.pending:
            if self.pending[name] != decision:
                raise ValueError('Pre-dispatch retry decision changed')
            del self.pending[name]
        elif path.exists():
            raise ValueError('Unexpected existing attempt during recovery')
        return None

    def finish(self):
        if self.used != set(self.completed) or self.pending:
            raise ValueError('Recovery has unconsumed attempts')
        self._flush()
