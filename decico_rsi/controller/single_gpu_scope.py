"""Validate the complete resource footprint of an isolated single-GPU run."""
import os

from common import read_json, digest
from project_paths import output_path


def validate_config(config, gpu):
    relocation = os.environ.get('DECICO_RSI_GPU_RELOCATION')
    original_gpu = gpu
    if relocation:
        receipt = read_json(output_path(relocation))
        if (receipt['config_sha256'] != digest(config)
                or receipt['destination_gpu'] != gpu
                or str(receipt['source_gpu']) != str(config['training']['gpu'])):
            raise ValueError('GPU relocation receipt differs from the frozen configuration')
        original_gpu = receipt['source_gpu']
    if str(config['training']['gpu']) != str(original_gpu):
        raise ValueError('Single-GPU training GPU differs from the launcher')
    parallel = config.get('parallel_evaluation', {})
    if parallel.get('enabled') or parallel.get('auto_discover'):
        raise ValueError('Single-GPU isolation requires parallel GPU discovery disabled')
    original_allowed = parallel.get('allowed_gpus', [])
    narrowed = (relocation and receipt.get('restrict_to_destination') is True
                and receipt.get('source_allowed_gpus') == original_allowed)
    if set(original_allowed) - {original_gpu} and not narrowed:
        raise ValueError('Single-GPU configuration admits another GPU')
    if config.get('user_simulator'):
        raise ValueError('Single-GPU isolation requires the lane-owned Student simulator')


def resources(config):
    from controller.seed_service import alive
    from controller.service_admission import validate_receipt
    from controller.resource_locks import single_gpu_resources
    from controller.service_lease import endpoint_key
    spec = read_json(output_path(os.environ['DECICO_RSI_SINGLE_GPU_SPEC']))
    owner = spec.get('owner')
    if (spec.get('schema_version') != 1 or not isinstance(owner, dict)
            or not {'pid', 'start', 'uid'} <= set(owner) or not alive(owner)
            or set(spec.get('roles', {})) != {'student', 'teacher'}):
        raise ValueError('Invalid or stale single-GPU deployment')
    gpu, uuid = spec['gpu'], spec['uuid']
    validate_config(config, gpu)
    relocation = os.environ.get('DECICO_RSI_GPU_RELOCATION')
    if relocation and read_json(output_path(relocation))['destination_uuid'] != uuid:
        raise ValueError('GPU relocation UUID differs from the deployment')
    if (not isinstance(uuid, str) or not uuid.startswith('GPU-')
            or os.environ.get('CUDA_VISIBLE_DEVICES') not in (str(gpu), uuid)
            or os.environ.get('DECICO_RSI_TRAIN_GPU') != str(gpu)
            or os.environ.get('DECICO_RSI_TRAIN_LOCK') != spec.get('training_lock')):
        raise ValueError('Single-GPU deployment differs from training environment')
    output_path(spec['training_lock'])
    endpoints = []
    for role, service in spec['roles'].items():
        expected = (os.environ.get('DECICO_RSI_API_BASE') if role == 'student'
                    else config['data_service']['api_base'])
        if endpoint_key(service['endpoint']) != endpoint_key(expected):
            raise ValueError('Single-GPU deployment differs from configured endpoint')
        proof = validate_receipt(service['ownership'])
        launch = read_json(read_json(service['ownership'])['spec_path'])
        if (proof['endpoint'] != service['endpoint'] or proof['model'] != config[role]['name']
                or service['model'] != proof['model'] or launch['gpu'] != gpu
                or launch['uuid'] != uuid or launch['owner'] != spec['owner']
                or '--enable-sleep-mode' not in launch['command']):
            raise ValueError('Single-GPU service ownership or physical GPU differs')
        endpoints.append(service['endpoint'])
    if endpoint_key(endpoints[0]) == endpoint_key(endpoints[1]):
        raise ValueError('Student and Teacher require separate endpoints')
    return single_gpu_resources(uuid, endpoints)
