"""Bind live local worker dispatch evidence to the sealed experiment."""
from pathlib import Path
import socket

from common import read_json
from controller.seed_service import alive
from controller.service_lease import endpoint_key
from modeling.architecture import validate_weights
from modeling.gdn_adapter import EXPECTED_CLASS_HASH


def verify(config):
    from modeling import client
    from modeling.serving_backend import validate
    setting = validate(config)
    observed = {}
    for role, endpoint in (('student', client.AGENT_API_BASE), ('teacher', client.DATA_API_BASE)):
        if role not in config['serving_requirements']:
            continue
        folder = setting['receipt_dirs'].get(role)
        if not folder:
            raise ValueError('Missing ' + role + ' backend receipt directory; configure the lane before prepare')
        selected = config[role]
        architecture = validate_weights(selected['path'], selected['name'])
        accepted = []
        for path in Path(folder).glob('worker-*.json'):
            row = read_json(path)
            if row.get('host') != socket.gethostname(): continue
            if not alive(row.get('worker', {})) or not alive(row.get('api_owner', {})): continue
            if (row.get('model') != selected['name']
                    or Path(row.get('model_path', '')).resolve() != Path(selected['path']).resolve()
                    or endpoint_key(row.get('service_endpoint', '')) != endpoint_key(endpoint)
                    or row.get('requested_backend') != setting[role + '_gdn_prefill']
                    or row.get('versions', {}).get('vllm') != setting['vllm_version']
                    or row.get('architecture', {}).get('config_sha256') != architecture['config_sha256']):
                raise ValueError('Live worker identity/backend differs from sealed ' + role)
            if architecture['gdn']:
                expected = 'fla' if setting[role + '_gdn_prefill'] == 'fla' else row.get('selected_backend')
                if (row.get('class_sha256') != EXPECTED_CLASS_HASH
                        or expected not in ('fla', 'flashinfer')
                        or row.get('selected_backend') != expected
                        or row.get('forward_succeeded', 0) < 1):
                    raise ValueError('No successful selected GDN prefill proved for ' + role)
            accepted.append({'path': str(path.resolve()), 'worker': row['worker'],
                'selected_backend': row['selected_backend'], 'versions': row['versions'],
                'architecture': architecture})
        if not accepted:
            raise ValueError('No live matching ' + role + ' worker receipt; inspect the service log')
        observed[role] = accepted
    return observed
