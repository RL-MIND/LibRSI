"""Resume scored ALFWorld evaluations and add missing round Audits."""
from pathlib import Path
import time

from .evaluation import summarize
from .io import digest, read, sha256, write


def verify_outcome(directory, row, result, binding):
    trace = read(directory / 'trajectory.json')
    if (result.get('complete') is not True or type(result.get('resolved')) is not bool
            or result.get('error') or result['task_id'] != row['task_id']
            or result['split_role'] != row['split_role'] or result['split_group'] != row['split_group']
            or result['execution_model'] != binding['model'] or result['model_seed'] != binding['model_seed']
            or trace['task'] != row or trace['outcome'] != result
            or trace['harness_sha256'] != binding['harness_sha256'] or trace['env_seed'] != binding['env_seed']):
        raise ValueError('Saved evaluation outcome changed: ' + str(directory))


def evaluation_prefix(directory, rows, binding, *, allow_tail=False, summary_builder=None):
    build_summary=summary_builder or summarize
    if read(directory / 'binding.json') != binding:
        raise ValueError('Saved evaluation binding changed: ' + str(directory))
    summary_path = directory / 'summary.json'
    summary = read(summary_path) if summary_path.is_file() else None
    results = summary['results'] if summary else []
    if len(results) > len(rows) or (summary and summary != build_summary(results, len(rows))):
        raise ValueError('Saved evaluation summary changed: ' + str(directory))
    for row, result in zip(rows, results):
        episode = directory / row['task_id']
        if read(episode / 'outcome.json') != result:
            raise ValueError('Saved evaluation result differs from episode: ' + str(episode))
        verify_outcome(episode, row, result, binding)
    expected = {row['task_id'] for row in rows[:len(results)]}
    extra = {p.name for p in directory.iterdir() if p.is_dir()} - expected
    tail = {rows[len(results)]['task_id']} if allow_tail and len(results) < len(rows) else set()
    if not extra <= tail:
        raise ValueError('Unexpected unfinished evaluation evidence: ' + str(directory))
    return results


class RoundAuditResume:
    """Continue committed rounds or a completed LLAMBO search awaiting its gate."""

    def __init__(self, output, binding, initial_state, rows, reuse):
        self.output = output
        old = read(output / 'run.json')
        allowed = {'librsi/alfworld/' + n + '.py' for n in
                   ('campaign', 'learning', '__main__', 'round_audit_resume')}
        if ({k: v for k, v in old.items() if k != 'source_sha256'} !=
                {k: v for k, v in binding.items() if k != 'source_sha256'}
                or any(old['source_sha256'].get(n) != binding['source_sha256'].get(n)
                       for n in old['source_sha256'].keys() | binding['source_sha256'].keys() if n not in allowed)):
            raise ValueError('Round Audit resume changed the experiment binding')
        expected, receipt = reuse.cached['audit-initial']
        audit = output / 'audit-initial'
        if (read(audit / 'summary.json') != expected or read(audit / 'reuse.json') != receipt
                or read(audit / 'binding.json') != receipt['binding']):
            raise ValueError('Initial Audit reuse evidence changed')
        self.binding = binding
        self.costs = read(output / 'costs.json')
        self.events = read(output / 'events.json')
        schedule = read(output / 'schedule.json')
        if schedule != ['decico' if i % 2 == 0 else 'llambo' for i in range(binding['config']['rounds'])]:
            raise ValueError('Alternating round schedule changed')
        pool = output / 'bootstrap-pool/pool.jsonl'
        if not pool.is_file() or not 0 < len(self.events) <= len(schedule):
            raise ValueError('Round Audit resume requires a committed round and its initial pool')
        state = {**initial_state, 'data_path': str(pool)}
        for i, event in enumerate(self.events):
            directory = output / f'round-{i:03d}'
            if (event['iteration'] != i or event['operator'] != schedule[i] or event['parent'] != state
                    or event != read(directory / 'decision.json')):
                raise ValueError('Committed round sequence changed')
            read(directory / 'operator-state.json')
            if event['accepted']:
                state = event['candidate']
        if state != read(output / 'state.json'):
            raise ValueError('Committed model state changed')
        self.state = state
        pending = output / f'round-{len(self.events):03d}'
        if any(d.name > pending.name for d in output.glob('round-*') if d.is_dir()):
            raise ValueError('Unexpected uncommitted rounds')
        if pending.exists():
            if len(self.events) == len(schedule) or schedule[len(self.events)] != 'llambo':
                raise ValueError('Unexpected pending round')
            ledger = read(pending / 'llambo/journal.json')['steps']
            if (not ledger or not (pending / 'llambo/summary.json').is_file()
                    or any(s['status'] != 'complete' or s['result_sha256'] != digest(s['result'])
                           for s in ledger.values())):
                raise ValueError('Only a finished LLAMBO search may have a pending gate')
        self.tail = None
        count = 0
        for f in output.glob('round-*/**/binding.json'):
            directory = f.parent
            protocol = read(f)
            summary_path = directory / 'summary.json'
            summary = read(summary_path) if summary_path.is_file() else {}
            count += summary.get('executed_episodes', 0)
            role = directory.name.removesuffix('-parent').removesuffix('-candidate')
            if role not in ('selection', 'audit'):
                continue
            if protocol['rows_sha256'] != digest(rows[role]):
                raise ValueError('Saved formal evaluation task list changed')
            prefix = evaluation_prefix(directory, rows[role], protocol, allow_tail=True)
            if len(prefix) < len(rows[role]):
                next_row = rows[role][len(prefix)]
                path = directory / next_row['task_id']
                if path.exists():
                    if self.tail is not None:
                        raise ValueError('More than one unfinished evaluation episode')
                    result = read(path / 'outcome.json') if (path / 'outcome.json').exists() else {}
                    if result.get('complete'):
                        verify_outcome(path, next_row, result, protocol)
                    self.tail = (path, prefix, len(rows[role]), result)
        self.unpublished = self.costs['evaluated_episodes'] - count
        if self.unpublished not in (0, 1) or (self.unpublished and not (self.tail and self.tail[3].get('complete'))):
            raise ValueError('Formal evaluation accounting does not match saved outcomes')

    def admit(self):
        backup = self.output.parent / f'round-audit-resume-{time.time_ns()}'
        backup.mkdir()
        write(backup / 'receipt.json', {'resumed_binding': self.binding, 'costs_before': self.costs,
              'committed_rounds': len(self.events), 'state_sha256': sha256(self.output / 'state.json'),
              'interrupted_episode': str(self.tail[0]) if self.tail else None})
        if not self.tail:
            return
        path, prefix, expected, result = self.tail
        if not result.get('complete'):
            path.rename(backup / 'interrupted-episode')
            return
        if not self.unpublished:
            for key in ('model_calls', 'input_tokens', 'output_tokens', 'environment_steps'):
                self.costs[key] += result[key]
            self.costs['usage_complete'] &= result['usage_complete']
            self.costs['evaluated_episodes'] += 1
            write(self.output / 'costs.json', self.costs)
        write(path.parent / 'summary.json', summarize(prefix + [result], expected))
