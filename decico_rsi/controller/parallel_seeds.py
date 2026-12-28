"""Parallelize independent seeds, keeping each old/new pair on one service lane."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

from common import AGENT_API_BASE, digest, file_sha256, read_json, write_json
from infra import InfraError, InspectionRequired
from project_paths import child_environment, output_path

_route = threading.local()


def validate(config):
    cfg = config.get('parallel_evaluation', {})
    if not isinstance(cfg, dict) or type(cfg.get('enabled', False)) is not bool:
        raise ValueError('parallel_evaluation.enabled must be boolean')
    if type(cfg.get('auto_discover',False)) is not bool:
        raise ValueError('auto_discover must be boolean')
    for key in ('allowed_gpus', 'excluded_gpus', 'primary_gpus'):
        value = cfg.get(key, [])
        if not isinstance(value, list) or any(type(n) is not int or n < 0 for n in value):
            raise ValueError('GPU authorization fields must contain nonnegative integer indices')
    for key, default in (('max_parallel_seeds', 3), ('min_free_memory_mb', 76000),
                         ('startup_timeout_seconds', 1200)):
        if type(cfg.get(key, default)) is not int or cfg.get(key, default) < 1:
            raise ValueError('Positive integer required for ' + key)
    return cfg


@contextmanager
def seed_pool(config, directory, count):
    cfg = validate(config)
    if not cfg.get('enabled') or count < 2 or getattr(_route, 'value', None):
        yield lambda function, items: [function(item) for item in items]
        return
    from controller.seed_service import replicas
    directory = output_path(directory)
    maximum = min(count, cfg.get('max_parallel_seeds', 3))
    with replicas(config, directory / 'services', maximum - 1) as (extra, notes):
        endpoints = [AGENT_API_BASE, *extra]
        write_json(directory / 'dispatch.json', {'mode': 'parallel' if extra else 'serial',
            'endpoints': endpoints, 'notes': notes, 'seed_count': count,
            'pairing': 'One seed lane; sequential old/new arms; seed IDs and task scope unchanged'})
        if not extra:
            yield lambda function, items: [function(item) for item in items]
            return
        available = queue.Queue()
        for endpoint in endpoints:
            available.put(endpoint)
        def mapped(function, items):
            def execute(item):
                endpoint = available.get()
                previous = getattr(_route, 'value', None)
                _route.value = {'endpoint': endpoint, 'directory': directory}
                try:
                    return function(item)
                finally:
                    _route.value = previous
                    available.put(endpoint)
            with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
                # Return in seed order, regardless of completion order.
                return list(pool.map(execute, items))
        yield mapped


def routed_evaluation(rows, state, config, output):
    route = getattr(_route, 'value', None)
    if route is None:
        return None
    from controller import call_meter
    from controller import seed_service
    from controller.state_assets import fingerprint
    request = {'rows': rows, 'state': state, 'config': config, 'output': str(Path(output).resolve()),
               'assets': fingerprint(state), 'endpoint': route['endpoint']}
    directory = route['directory'] / 'workers' / digest(request) / str(time.time_ns())
    request_path = directory / 'request.json'
    write_json(request_path, request)
    env = child_environment()
    env['DECICO_RSI_API_BASE'] = route['endpoint']
    if config.get('student'):
        env['DECICO_RSI_MODEL_NAME'] = config['student']['name']
        env['DECICO_RSI_BASE_MODEL'] = config['student']['path']
        env['DECICO_RSI_STUDENT_MODEL'] = config['student']['name']
    env['CUDA_VISIBLE_DEVICES'] = ''
    # A server-wide HTTP proxy must not intercept a local temporary replica.
    bypass = [env.get('NO_PROXY', env.get('no_proxy', '')), '127.0.0.1', 'localhost']
    host = urlparse(route['endpoint']).hostname
    if host:
        bypass.append(host)
    env['NO_PROXY'] = env['no_proxy'] = ','.join(x for x in bypass if x)
    # A thread-pool caller can disappear while its subprocess still talks to a
    # replica. Use the same owner-tracking supervisor as serving so controller
    # death or interruption reaps only this worker's private process group.
    spec_path = directory / 'worker-service.json'
    write_json(spec_path, {'owner': seed_service.identity(os.getpid()), 'gpu': '',
        'command': [sys.executable, '-B', '-m', 'controller.seed_worker', str(request_path)],
        'log': str(directory / 'worker.log')})
    with (directory / 'worker-supervisor.log').open('x') as log:
        child = subprocess.Popen([sys.executable, '-B', '-m', 'controller.seed_service',
            str(spec_path)], cwd=Path(__file__).resolve().parents[1], env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
        try:
            code = child.wait()
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=40)
    ledger = directory / 'calls.json'
    meter = call_meter._active
    if meter is not None and ledger.exists():
        with meter.lock:
            for key, call in read_json(ledger)['calls'].items():
                meter.doc['calls'][f'parallel:{directory}:{key}'] = copy.deepcopy(call)
            write_json(meter.path, meter.doc)
    receipt_path = directory / 'receipt.json'
    if not receipt_path.exists():
        raise InfraError(f'Seed worker exited {code} without receipt; inspect {directory}')
    receipt = read_json(receipt_path)
    if receipt.get('request_sha256') != digest(request):
        raise InspectionRequired('Parallel seed worker request mismatch')
    if receipt['status'] != 'complete' or code:
        error = receipt.get('error', 'Worker process failed')
        if receipt.get('inspection_required'):
            raise InspectionRequired(error)
        raise InfraError(error)
    result_path = directory / 'summary.json'
    if receipt.get('result_sha256') != file_sha256(result_path) or fingerprint(state) != request['assets']:
        raise InspectionRequired('Parallel seed result or state assets changed')
    return read_json(result_path)
