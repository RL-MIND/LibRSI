"""Bind base-model evidence from a previous ALFWorld learning run."""
from pathlib import Path

from .campaign import ROOT
from .evaluation import summarize
from .harness import initial
from .io import digest, read, sha256, write


class BaselineReuse:
    def __init__(self, directory, config, rows, manifest, partition, model, base, *, audit_only=False):
        self.directory = Path(directory).resolve()
        old = read(self.directory / 'run.json')
        if (old['base'] != {'name': model, 'path': str(Path(base).resolve())}
                or old['partition_sha256'] != sha256(Path(partition) / 'manifest.json')
                or (old['rows_sha256'].get('audit') != digest(rows['audit']) if audit_only else
                    old['rows_sha256'] != {role: digest(tasks) for role, tasks in rows.items()})
                or any(old['config'][key] != config[key] for key in
                       ('seed', 'execution', 'backend', 'bootstrap_samples_per_task'))
                or old['backend'] != 'dedicated_local_transformers_not_shared_vllm'):
            raise ValueError('Prior ALFWorld baseline differs from the requested model or protocol')
        source_hashes = {Path(name).as_posix(): value for name, value in old['source_sha256'].items()}
        for module in ('evaluation', 'env', 'worker', 'model_worker', 'harness'):
            path = f'librsi/alfworld/{module}.py'
            if sha256(ROOT / path) != source_hashes.get(path):
                raise ValueError('Prior ALFWorld baseline execution source changed: ' + path)
        self.model = model
        self.seed = config['seed']
        self.execution = config['execution']
        self.env_seed = manifest['seed']
        self.pool = self.directory / 'bootstrap-pool/pool.jsonl'
        self.cached = {'audit-initial': self.verify('audit-initial', rows['audit'])}
        if audit_only:
            return
        for role in ('selection',):
            name = role + '-parent'
            if (self.directory / 'round-000' / name / 'summary.json').is_file():
                self.cached[name] = self.verify('round-000/' + name, rows[role])

    def verify(self, name, rows):
        source = self.directory / name
        binding = {'harness_sha256': digest(initial()), 'model': self.model,
                   'model_seed': self.seed, 'env_seed': self.env_seed,
                   'rows_sha256': digest(rows), 'execution': self.execution}
        if read(source / 'binding.json') != binding:
            raise ValueError('Prior ALFWorld evaluation binding changed: ' + name)
        paths = [source / row['task_id'] / 'outcome.json' for row in rows]
        results = [read(p) for p in paths]
        for row, result in zip(rows, results):
            if (result['execution_model'] != self.model or result['model_seed'] != self.seed
                    or result['task_id'] != row['task_id'] or result['split_group'] != row['split_group']
                    or result['split_role'] != row['split_role'] or type(result['resolved']) is not bool
                    or result.get('error')):
                raise ValueError('Prior ALFWorld outcome is unscored or misaligned')
        summary = summarize(results, len(rows))
        if not summary['complete'] or summary != read(source / 'summary.json'):
            raise ValueError('Prior ALFWorld baseline summary disagrees with its episodes')
        return summary, {
            'source': str(source), 'binding': binding,
            'evidence_sha256': {str(p): sha256(p) for p in
                                [source / 'binding.json', source / 'summary.json', *paths]},
        }

    def evaluate(self, state, output, rows):
        output = Path(output)
        entry = self.cached.get(output.name)
        if entry is None or state.get('adapter_path') or state['model'] != self.model:
            return None
        summary, receipt = entry
        if (receipt['binding']['rows_sha256'] != digest(rows)
                or digest(read(Path(state['harness']) / 'artifact.json')) != receipt['binding']['harness_sha256']):
            raise ValueError('Cached baseline cannot be used with changed tasks or Harness')
        if any(sha256(path) != value for path, value in receipt['evidence_sha256'].items()):
            raise ValueError('Cached baseline evidence changed')
        output.mkdir(parents=True, exist_ok=False)
        write(output / 'reuse.json', receipt)
        write(output / 'binding.json', receipt['binding'])
        write(output / 'summary.json', summary)
        return summary

    def failed_attempt(self, row, attempts):
        return failed_bootstrap_attempt(self.pool.parent, row, attempts, self.model, self.seed)


def failed_bootstrap_attempt(directory, row, attempts, model, seed):
    for index in range(attempts):
        path = Path(directory) / row['task_id'] / str(index)
        result = read(path / 'outcome.json')
        binding = read(path / 'rerest-binding.json')
        if (result['execution_model'] != model or result['model_seed'] != seed + index
                or binding['row_sha256'] != digest(row) or binding['temperature'] != 0.7
                or not result['complete'] or type(result['resolved']) is not bool):
            raise ValueError('Prior Improve bootstrap attempt differs from the base model')
        if not result['resolved']:
            return path
    return None
