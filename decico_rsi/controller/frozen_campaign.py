"""Seal a nonrecursive campaign before learning; verify it before final reporting."""
from pathlib import Path
from common import digest, file_sha256, read_json, write_json
from controller.improver_trial import runtime_hashes
from controller.assistance_protocol import validate_config
from learning.scope import load_partition


def seal(root):
    root = Path(root).resolve()
    config = read_json(root / 'config.json')
    validate_config(config)
    if config.get('rule_revision_mode') != 'frozen' or (root / 'run').exists():
        raise ValueError('A frozen plan requires frozen rules and an unused run')
    load_partition(config)
    plan = {'schema_version': 1, 'root': str(root),
            'config_sha256': file_sha256(root / 'config.json'),
            'runtime_sha256': digest(runtime_hashes(root / 'runtime')),
            'source_manifest_sha256': file_sha256(root / 'source-manifest.json'),
            'partition_manifest_sha256': file_sha256(Path(config['data']) / 'manifest.json')}
    write_json(root / 'frozen-plan.json', plan)
    return plan


def verify(root, expected_config=None):
    root = Path(root).resolve()
    plan = read_json(root / 'frozen-plan.json')
    config = read_json(root / 'config.json')
    if (plan['root'] != str(root)
            or plan['config_sha256'] != file_sha256(root / 'config.json')
            or plan['runtime_sha256'] != digest(runtime_hashes(root / 'runtime'))
            or plan['source_manifest_sha256'] != file_sha256(root / 'source-manifest.json')
            or plan['partition_manifest_sha256'] != file_sha256(Path(config['data']) / 'manifest.json')
            or expected_config is not None and config != expected_config):
        raise ValueError('Frozen campaign inputs changed')
    validate_config(config)
    load_partition(config)
    return config
