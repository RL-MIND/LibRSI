"""Explicit, hash-bound recovery of completed evaluations in the same campaign.

Only declared output locations can recover, once per controller invocation.
Candidate/confirmation evaluations use their normal evaluator. Source files
remain untouched, and recovered summaries retain their original evidence paths.
"""
from pathlib import Path
import shutil

from common import digest, file_sha256, read_json, write_json


class EvaluationRecovery:
    def __init__(self, spec, output):
        self.output = Path(output).resolve()
        self.used = set()
        self.entries = {}
        if spec is None:
            return
        path = Path(spec['manifest'])
        if file_sha256(path) != spec['sha256']:
            raise ValueError('Evaluation recovery manifest changed')
        doc = read_json(path)
        self.manifest_sha256 = spec['sha256']
        campaign = Path(doc['campaign_root']).resolve()
        if not self.output.is_relative_to(campaign):
            raise ValueError('Recovery destination outside campaign')
        for key, entry in doc['evaluations'].items():
            if (key != 'iterations/000/improve'
                    and not (key.startswith('selection/') and len(Path(key).parts) == 2)):
                raise ValueError('Recovery restricted to initial baseline and first learning batch')
            source = Path(entry['source']).resolve()
            if not source.is_relative_to(campaign) or source.is_relative_to(self.output):
                raise ValueError('Recovery source outside campaign or inside destination')
            self.entries[key] = entry

    def recover(self, rows, state, config, directory):
        directory = Path(directory).resolve()
        key = str(directory.relative_to(self.output))
        if key not in self.entries or key in self.used:
            return None
        entry = self.entries[key]
        effective = {k: v for k, v in config.items()
                     if k not in ('evaluation_recovery', 'continuation_manifest')}
        if (digest(rows) != entry['rows_sha256'] or digest(state) != entry['state_sha256']
                or digest(effective) != entry['config_sha256']):
            raise ValueError('Evaluation recovery input identity mismatch')
        source = Path(entry['source']).resolve()
        expected = entry['files']
        actual = {str(f.relative_to(source)): file_sha256(f)
                  for f in source.rglob('*') if f.is_file()}
        if actual != expected:
            raise ValueError('Evaluation recovery source files changed')
        summary = read_json(source / 'summary.json')
        results = summary['results']
        keys = lambda seq: [(r['domain'], str(r['task_id'])) for r in seq]
        if (not summary.get('complete') or keys(rows) != keys(results)
                or summary['total'] != len(rows)
                or summary['resolved'] != sum(bool(r['resolved']) for r in results)
                or summary['score'] != summary['resolved'] / max(1, len(rows))):
            raise ValueError('Evaluation recovery incomplete or inconsistent results')
        harness = read_json(Path(state['harness']) / 'artifact.json')
        for result in results:
            if (result.get('execution_model') != state['model']
                    or result.get('execution_backend') != 'student'
                    or result.get('execution_harness_sha256') != digest(harness)):
                raise ValueError('Evaluation recovery execution identity mismatch')
        if directory.exists() and any(directory.iterdir()):
            raise ValueError('Recovery destination already contains artifacts')
        shutil.copytree(source, directory, dirs_exist_ok=True)
        write_json(directory / 'recovery-receipt.json', {
            'source': str(source), 'manifest_sha256': self.manifest_sha256,
            'rows_sha256': entry['rows_sha256'], 'state_sha256': entry['state_sha256'],
            'summary_sha256': expected['summary.json'], 'executed_again': False,
            'note': 'Completed same-campaign evaluation recovered; original evidence paths retained.'})
        self.used.add(key)
        return summary
