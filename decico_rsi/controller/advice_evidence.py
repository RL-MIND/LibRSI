"""Explicit evidence views; no held-out transcripts or answers enter advice."""
from collections import Counter
from common import digest, read_jsonl


def diagnosis_view(diagnosis):
    evidence = []
    for row in diagnosis.get('evidence', [])[:12]:
        if row.get('split_role', 'improve') != 'improve':
            raise ValueError('Advice diagnosis must be improve-only')
        evidence.append({k: row[k] for k in ('domain', 'task_id', 'failure_labels',
                                            'benchmark_resolved', 'resolved') if k in row})
    return {'counts': diagnosis.get('counts', {}), 'summary': diagnosis.get('summary', ''),
            'evidence': evidence, 'scope': 'inner_improve'}


def model_evidence(state, diagnosis, info, record, history):
    samples = read_jsonl(state['data_path'])
    pool_sha = info.get('pool_sha256')
    refs = {
        'diagnosis': diagnosis_view(diagnosis),
        'pool_coverage': {'samples': len(samples),
                          'domains': dict(Counter(s['task']['domain'] for s in samples)),
                          'failure_types': dict(Counter(l for s in samples for l in s.get('failure_labels', []))),
                          'origins': dict(Counter(s.get('assistance', {}).get('arm', s.get('origin', 'organic')) for s in samples))},
        'training_health': info.get('health'),
        'training_summary': {k: info[k] for k in ('recipe', 'train_samples', 'val_samples', 'dropped',
                                                  'train_seconds') if k in info},
        'local': info.get('local'),
    }
    gate = record.get('gate')
    if gate:
        refs['outer_summary'] = {k: gate[k] for k in ('accepted', 'gains', 'regressions', 'delta',
                                                     'total', 'acceptance_rule') if k in gate}
    refs['recipe_history'] = [
        {k: h[k] for k in ('recipe', 'health', 'local', 'evidence_scope') if k in h}
        for h in history if h.get('pool_sha256') == pool_sha][-20:]
    return {'schema_version': 1, 'references': refs, 'evidence_sha256': digest(refs),
            'scope': 'improve evidence and committed aggregate selection only'}
