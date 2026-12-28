"""Start a new campaign from a hash-pinned, previously accepted state."""
import copy
from pathlib import Path

from common import digest, file_sha256, read_json, read_jsonl, write_json, write_jsonl
from learning.trajectories import validate_pool
from harness import manager


def load_bootstrap(spec, output, improve):
    manifest_path = Path(spec['manifest'])
    if file_sha256(manifest_path) != spec['sha256']:
        raise ValueError('Bootstrap manifest changed')
    manifest = read_json(manifest_path)
    files = manifest['files']
    for name, entry in files.items():
        if file_sha256(entry['path']) != entry['sha256']:
            raise ValueError('Bootstrap source changed: ' + name)
    frozen = read_json(files['frozen']['path'])
    state = copy.deepcopy(frozen['final_state'])
    if not any(row.get('accepted') and row.get('state') == state
               for row in frozen['history']):
        raise ValueError('Bootstrap state has no accepted selection decision')
    adapter = Path(state['adapter_path']).resolve()
    for key, filename in [('adapter', 'adapter_model.safetensors'),
                          ('adapter_config', 'adapter_config.json')]:
        if Path(files[key]['path']).resolve() != adapter / filename:
            raise ValueError('Bootstrap adapter identity mismatch')
    artifact_path = Path(state['harness']) / 'artifact.json'
    if Path(files['harness']['path']).resolve() != artifact_path.resolve():
        raise ValueError('Bootstrap harness identity mismatch')
    artifact = read_json(artifact_path)
    manager.validate_artifact(artifact)
    samples = read_jsonl(files['pool']['path'])
    registry = read_jsonl(files['registry']['path'])
    lookup = {(r['domain'], str(r['task_id'])): r for r in registry}
    validate_pool(samples, improve, synthetic_registry=lookup)
    if len({s['sample_id'] for s in samples}) != len(samples):
        raise ValueError('Bootstrap pool contains duplicate sample IDs')
    output = Path(output)
    state['harness'] = str(manager.save_version(output / 'harness/versions', artifact).resolve())
    pool = output / 'bootstrap/training-pool.jsonl'
    write_jsonl(pool, samples)
    write_jsonl(output / 'synthetic/registry.jsonl', registry)
    failures = read_json(files['task_failures']['path'])
    receipt = {'manifest_sha256': spec['sha256'], 'source_state': frozen['final_state'],
               'initial_state': state, 'pool_sha256': file_sha256(pool),
               'samples': len(samples), 'registry_tasks': len(registry),
               'previous_history_imported': False,
               'note': 'New campaign evaluates its own baseline; historical sealed results are not imported.'}
    write_json(output / 'bootstrap/receipt.json', receipt)
    return {'state': state, 'training_pool': str(pool), 'task_failures': failures,
            'history': [], 'recipe_history': []}
