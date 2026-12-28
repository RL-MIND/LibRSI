"""Explicit, hash-bound migration of unaffected initial baseline tasks.

Both successes and failures are inherited. No labels select the migration set.
Original campaigns remain immutable; the new campaign declares the amendment.
"""
from copy import deepcopy
import shutil
from pathlib import Path

from common import digest, file_sha256, read_json, write_json
from infra import InspectionRequired

ALLOWED_RUNTIME_CHANGES = {
    'modeling/client.py', 'modeling/reliability_protocol.py',
    'modeling/generation_recovery.py', 'modeling/structured_recovery.py',
    'modeling/service_probe.py',
    'benchmarks/bfcl_multiturn.py', 'controller/evaluation_records.py',
    'controller/completed_task_recovery.py'}


def build_manifest(campaign, destination):
    root = Path(campaign).resolve()
    from controller.frozen_campaign import verify
    verify(root)
    status = read_json(root/'run/status.json')
    state = read_json(root/'run/controller-state.json')
    if (status.get('phase') != 'initial_selection' or state['history']
            or state.get('training_pool') or state['state'].get('recipe') is not None):
        raise ValueError('Only an unoptimized initial Selection baseline may migrate')
    caches = list((root/'run/selection').glob('*/evaluation-tasks.json'))
    if len(caches) != 1:
        raise ValueError('Expected exactly one initial Selection task cache')
    cache = read_json(caches[0])
    files = {str(f.relative_to(root)): file_sha256(f)
             for f in caches[0].parent.rglob('*') if f.is_file()}
    for f in [root/'config.json', root/'frozen-plan.json', root/'source-manifest.json',
              root/'run/controller-state.json', root/'partition/manifest.json']:
        files[str(f.relative_to(root))] = file_sha256(f)
    doc = {'version': 1, 'source_campaign': str(root),
           'cache': str(caches[0].relative_to(root)), 'files': files,
           'count': len(cache['tasks']), 'all_completed_tasks_included': True,
           'amendment': 'Only fully received malformed BFCL drafts gain bounded recovery; '
                        'no original completed task reached that error branch.'}
    write_json(destination, doc)
    return {'version': 1, 'manifest': str(Path(destination).absolute()),
            'sha256': file_sha256(Path(destination))}


def comparable_config(config):
    c = deepcopy(config)
    for key in ('data', 'structured_output_recovery', 'completed_task_recovery'):
        c.pop(key, None)
    if c.get('serving_backend', {}).get('receipt_dirs'):
        c['serving_backend']['receipt_dirs'] = {
            role: '<verified-worker-receipt>' for role in c['serving_backend']['receipt_dirs']}
    return c


def harness_hashes(state):
    root = Path(state['harness'])
    return {str(p.relative_to(root)): file_sha256(p) for p in root.rglob('*') if p.is_file()}


def inherit_completed(records, rows, state, config):
    spec = config.get('completed_task_recovery')
    if not spec:
        return
    # Only initial Selection; confirmations, candidate evaluations and Improve
    # must obtain their own observations. No outcome may be inherited twice.
    campaign = records.root.parents[2]
    run = campaign/'run'
    if (records.root.parent != run/'selection' or config.get('_attempt') is not None
            or any(r.get('split_role') != 'selection' for r in rows)
            or (run/'baseline.json').exists()):
        return
    receipt = records.root/'completed-task-recovery.json'
    if receipt.exists():
        return  # TaskRecords has already revalidated every imported evidence hash.
    manifest = Path(spec['manifest'])
    if spec.get('version') != 1 or file_sha256(manifest) != spec['sha256']:
        raise InspectionRequired('Completed-task recovery manifest changed')
    doc = read_json(manifest);source = Path(doc['source_campaign'])
    for relative, sha in doc['files'].items():
        p = source/relative
        if '..' in Path(relative).parts or not p.is_relative_to(source) or file_sha256(p) != sha:
            raise InspectionRequired('Original completed-task evidence changed')
    from controller.frozen_campaign import verify
    old = verify(source)
    if comparable_config(config) != comparable_config(old):
        raise InspectionRequired('Recovery altered experiment settings beyond declared format handling')
    if file_sha256(Path(config['data'])/'manifest.json') != file_sha256(source/'partition/manifest.json'):
        raise InspectionRequired('Recovery partition changed')
    old_hashes = read_json(source/'source-manifest.json')['sha256']
    new_hashes = read_json(campaign/'source-manifest.json')['sha256']
    changed = {k for k in old_hashes.keys() | new_hashes.keys() if old_hashes.get(k) != new_hashes.get(k)}
    if not changed or changed - ALLOWED_RUNTIME_CHANGES:
        raise InspectionRequired('Recovery runtime changed outside the audited amendment')
    old_state = read_json(source/'run/controller-state.json')['state']
    a,b = deepcopy(old_state),deepcopy(state)
    a.pop('harness');b.pop('harness')
    if a != b or harness_hashes(old_state) != harness_hashes(state):
        raise InspectionRequired('Recovery model or Harness changed')
    cache_path = source/doc['cache'];cache = read_json(cache_path)
    rowmap = {records.key(row): row for row in rows}
    if len(cache['tasks']) != doc['count'] or set(cache['tasks']) - rowmap.keys():
        raise InspectionRequired('Recovery task set changed')
    mappings = []
    for key,entry in sorted(cache['tasks'].items()):
        row = rowmap[key]
        if entry['row_sha256'] != digest(row):
            raise InspectionRequired('Recovery row changed')
        for relative,sha in entry['evidence_sha256'].items():
            if file_sha256(cache_path.parent/relative) != sha:
                raise InspectionRequired('Recovery cached evidence changed')
        original = cache_path.parent/entry['outcome']
        result = read_json(original)
        if key in records.results:
            # An interrupted import may resume, but never resample a completed task.
            continue
        target = records.root/'evaluation-attempts'/'inherited-v1'/original.parent.name
        if target.exists():
            raise InspectionRequired('Uncommitted recovery directory requires inspection')
        shutil.copytree(original.parent, target)
        original_sha = file_sha256(original)
        result['episode_dir'] = str(target)
        write_json(target/'outcome.json', result)
        provenance = {'original_outcome': str(original), 'original_sha256': original_sha,
                      'amendment_manifest_sha256': spec['sha256'],
                      'changed_fields': ['episode_dir'], 'executed_again': False}
        write_json(target/'inheritance-provenance.json', provenance)
        records.commit(row, result)
        mappings.append(provenance)
    write_json(receipt, {'version': 1, 'manifest_sha256': spec['sha256'],
                        'inherited': doc['count'], 'all_successes_and_failures_included': True,
                        'runtime_changes': sorted(changed), 'mappings': mappings})
