"""Require C to run through sealed recursive/branch entry points."""
from pathlib import Path

from common import file_sha256, read_json
from controller.assistance_protocol import is_v2, settings


def validate_entry(config, output):
    if not is_v2(config) or settings(config)['experiment_arm'] != 'C':
        return
    output = Path(output).resolve()
    role = settings(config)['execution_role']
    if role in ('production', 'production_final'):
        marker = output.parent / 'generation.json'
        if (not marker.is_file() or len(output.parents) < 3 or
                not (output.parents[2] / 'recursive-plan.json').is_file()):
            raise ValueError('V2 C must start through run_recursive.py --campaign <prepared C>; '
                             'running C.json directly does not execute meta trials')
        if read_json(marker).get('contract', {}).get('config') != config:
            raise ValueError('V2 C generation configuration differs from its sealed contract')
    elif role == 'rule_trial':
        request_path = output.parents[2] / 'request.json'
        if not request_path.is_file():
            raise ValueError('V2 C trial must have a prepared same-start trial request')
        entries = [entry for entry in read_json(request_path).get('branches', [])
                   if Path(entry['directory']).resolve() == output.parent]
        cfg_path = output.parent / 'config.json'
        if (len(entries) != 1 or not cfg_path.is_file() or read_json(cfg_path) != config or
                file_sha256(cfg_path) != entries[0]['config_sha256']):
            raise ValueError('V2 C trial does not match a sealed old/new branch')
