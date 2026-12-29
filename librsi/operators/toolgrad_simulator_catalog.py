"""Load the pinned ToolGrad auxiliary environments from a private file."""
import os
from pathlib import Path

VERSION = 'toolgrad-simulator-v1'
CATALOG_SHA256 = 'f6852c0109183fd2d62728037e427ccbc14ecf82c3a8f05dc80dd97d3eb2be87'
CATALOG = Path(__file__).resolve().parents[1] / 'resources/toolgrad_simulator_catalog.json'


def environments():
    from common import digest, file_sha256, read_json
    path = Path(os.environ.get('LIBRSI_TOOLGRAD_CATALOG') or CATALOG)
    if not path.is_file():
        raise FileNotFoundError('BFCL ToolGrad requires the frozen simulator catalog. Set LIBRSI_TOOLGRAD_CATALOG.')
    if file_sha256(path) != CATALOG_SHA256:
        raise ValueError('ToolGrad auxiliary simulator catalog changed')
    catalog = read_json(path)
    if catalog['version'] != 1 or not catalog['entries']:
        raise ValueError('Invalid simulator catalog')
    result = []
    for entry in catalog['entries']:
        scene = entry['scene']
        if set(entry) != {'scene', 'split_group'} or set(scene) != {
                'category', 'initial_config', 'involved_classes', 'tools'}:
            raise ValueError('Simulator catalog must contain only environment metadata')
        result.append({**scene, 'task_id': digest(scene), 'split_group': entry['split_group'],
                       'missed_function': {}})
    return result


def validate_source(bundle):
    from common import digest
    source = bundle['source']
    if source.get('catalog_sha256') != CATALOG_SHA256:
        raise ValueError('Unrecognized ToolGrad simulator catalog')
    for row in environments():
        scene = {key: row[key] for key in ('category', 'initial_config', 'involved_classes', 'tools')}
        if (source == {'catalog_sha256': CATALOG_SHA256, 'scene_id': digest(scene),
                      'split_group': row['split_group']} and bundle['scenario'] == scene):
            return
    raise ValueError('ToolGrad scenario is outside the frozen simulator catalog')
