"""External ToolGrad supervision: replayable provenance, no invented BFCL parent."""
import json
import random
from pathlib import Path

from .toolgrad_core import usable_response

VERSION = 'toolgrad-executed-v1'
SYSTEM = ('Select the necessary tool calls. Reply only with a JSON array of objects '
          'with keys "name" and "arguments". If no listed tool can satisfy the request, '
          'return []. Available tools:\n')


def build_sample(bundle_path, *, negative=False):
    from common import digest, file_sha256, read_json
    bundle_path = Path(bundle_path).resolve()
    bundle = read_json(bundle_path)
    from .toolgrad_backend import load_catalog
    catalog = load_catalog(bundle['catalog_path'], bundle['catalog_sha256'])['tools']
    workflow = bundle['generated']['workflow']
    by_name = {t['schema']['function']['name']: t for t in catalog}
    steps = [s for chain in workflow['chains'].values() for s in chain]
    if not steps:
        raise ValueError('An empty workflow is not a ToolGrad sample')
    calls = [{'name': s['name'], 'arguments': s['arguments']} for s in steps]
    for step in steps:
        if step.get('success') is not True or not usable_response(step['output']):
            raise ValueError('ToolGrad training cannot include failed API executions')
        from jsonschema import validate
        validate(step['arguments'], by_name[step['name']]['schema']['function']['parameters'])
        receipt = read_json(step['receipt'])
        request_path = Path(step['receipt']).with_name('request.json')
        binding = read_json(request_path)
        request = binding['request']
        if (receipt != step['output'] or binding['result_sha256'] != digest(receipt)
            or request['arguments'] != step['arguments'] or request['route'] != by_name[step['name']]['route']):
            raise ValueError('ToolGrad call differs from its actual execution receipt')
    # Validate selected calls against the recorded successful executor reports.
    trace = bundle['generated']['trace']
    if not trace or trace[-1]['after'] != workflow:
        raise ValueError('ToolGrad workflow is not the final recorded update')
    committed = []
    previous = {'chains': {}, 'query': '', 'response': ''}
    for event in trace:
        if event['before'] != previous:
            raise ValueError('Discontinuous ToolGrad workflow trace')
        previous = event['after']
        if event['after'] != event['before']:
            choice = event['selection']
            chosen = [r['step'] for r in event['reports'] if r['success'] and r['id'] == choice['id']]
            if len(chosen) != 1:
                raise ValueError('ToolGrad selector must commit exactly one success')
            committed.extend(chosen)
    if sorted(map(digest, committed)) != sorted(map(digest, steps)):
        raise ValueError('ToolGrad workflow contains unselected or lost API steps')
    positives = set(s['name'] for s in steps)
    pool_names = bundle['negative_tools' if negative else 'candidate_tools']
    if not pool_names or len(set(pool_names)) != len(pool_names):
        raise ValueError('ToolGrad candidate tools must be unique and nonempty')
    if negative:
        families = {by_name[n]['family'] for n in positives}
        if any(by_name[n]['family'] in families for n in pool_names):
            raise ValueError('Negative example contains a positive tool family')
    elif not positives <= set(pool_names):
        raise ValueError('Positive API missing from candidate pool')
    tools = [by_name[n]['schema'] for n in pool_names]
    # All variants and exact repeated workflows share a holdout group.
    semantic = digest(calls)
    group = digest(['toolgrad-workflow-group-v1', semantic])
    task = {'domain': 'toolgrad', 'task_id': 'toolgrad-' + semantic,
            'benchmark': 'external_toolbench_synthetic'}
    item = {'task': task, 'category': 'synthetic_tool_use', 'origin': 'toolgrad_student',
            'split_role': 'improve', 'split_group': group, 'failure_labels': [],
            'messages': [{'role': 'system', 'content': SYSTEM + json.dumps(tools, ensure_ascii=False)},
                         {'role': 'user', 'content': workflow['query']}],
            'target': {'role': 'assistant', 'content': json.dumps([] if negative else calls, ensure_ascii=False)},
            'tools': None,
            'verification': {'alignment_version': VERSION, 'resolved': True,
                'kind': 'external_executed_synthetic', 'benchmark_score_claim': False,
                'negative': negative, 'bundle': str(bundle_path),
                'bundle_sha256': file_sha256(bundle_path)}}
    item['sample_id'] = digest([VERSION, semantic, negative, item['messages'], item['target']])
    return item


def validate_sample(sample, allowed=None):
    if sample.get('verification', {}).get('alignment_version') in ('toolgrad-bfcl-v1', 'toolgrad-simulator-v1'):
        from .toolgrad_bfcl import validate_sample as validate_bfcl
        return validate_bfcl(sample, allowed)
    from common import file_sha256
    proof = sample['verification']
    if file_sha256(proof['bundle']) != proof['bundle_sha256']:
        raise ValueError('ToolGrad provenance bundle changed')
    if sample != build_sample(proof['bundle'], negative=proof['negative']):
        raise ValueError('ToolGrad sample differs from its execution evidence')
    return True


def compile_bundle(generated, catalog, ranked, directory, *, seed, candidate_tools=10,
                   include_negative=False, metadata=None, catalog_path=None):
    from common import write_json, file_sha256
    workflow = generated['workflow']
    steps = [s for chain in workflow['chains'].values() for s in chain]
    if not steps:
        return []
    positives = list(dict.fromkeys(s['name'] for s in steps))
    if len(positives) > candidate_tools:
        # Never silently drop a ground-truth API to meet p.
        return []
    candidates = positives + [n for n in ranked if n not in positives][:candidate_tools-len(positives)]
    if len(candidates) != candidate_tools:
        return []
    random.Random(seed).shuffle(candidates)
    by_name = {t['schema']['function']['name']: t for t in catalog}
    forbidden = {by_name[n]['family'] for n in positives}
    negatives = [n for n in ranked if by_name[n]['family'] not in forbidden]
    random.Random(seed + 1).shuffle(negatives)
    negatives = negatives[:candidate_tools] if include_negative and len(negatives) >= candidate_tools else []
    if catalog_path is None:
        catalog_path = Path(directory) / 'catalog.json'
        write_json(catalog_path, {'format': 'toolgrad-catalog-v1', 'source': 'ToolBench', 'tools': catalog})
    bundle = {'format': VERSION, 'catalog_path': str(Path(catalog_path).resolve()),
              'catalog_sha256': file_sha256(catalog_path), 'generated': generated,
              'candidate_tools': candidates, 'negative_tools': negatives, 'metadata': metadata or {}}
    path = Path(directory) / 'bundle.json'
    write_json(path, bundle)
    result = [build_sample(path)]
    if negatives:
        result.append(build_sample(path, negative=True))
    return result


def readiness(samples, initial_ids, contract):
    # This method has no error-correction quota or BFCL category quota.
    from librsi.operators.rerest_samples import readiness as pooled_readiness
    return pooled_readiness(samples, initial_ids, contract)
