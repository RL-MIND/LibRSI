"""Coordinate requests across two vLLM sleep-mode services on one GPU.

Only a deployment explicitly named by DECICO_RSI_SINGLE_GPU_SPEC is affected.
Both API/worker processes remain alive, so normal backend identity and forward
evidence checks still apply. Level-1 sleep preserves original weights on CPU.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
import subprocess

import httpx


def sleeping(endpoint):
    origin = endpoint.removesuffix('/v1').rstrip('/')
    with httpx.Client(timeout=300, trust_env=False) as client:
        response = client.get(origin + '/is_sleeping')
        response.raise_for_status()
        value = response.json().get('is_sleeping')
        if type(value) is not bool:
            raise ValueError('vLLM returned no sleep-state evidence')
        return value


def transition(endpoint, action):
    origin = endpoint.removesuffix('/v1').rstrip('/')
    with httpx.Client(timeout=300, trust_env=False) as client:
        response = client.post(origin + '/' + action,
                               params={'level': 1, 'mode': 'wait'} if action == 'sleep' else {})
        response.raise_for_status()
    if sleeping(endpoint) != (action == 'sleep'):
        raise ValueError('vLLM did not reach requested ' + action + ' state')


def validate_services(spec, role, allow_active=False):
    """Verify ownership and quarantine before admitting a request or switch."""
    from controller.service_admission import validate_receipt
    from modeling.http_admission import _root, endpoint_key
    if role not in ('student', 'teacher') or set(spec['roles']) != {'student', 'teacher'}:
        raise ValueError('Single-GPU deployment requires Student and Teacher')
    for name, service in spec['roles'].items():
        root, key = _root(), endpoint_key(service['endpoint'])
        if ((root / (key + '.blocked.json')).exists()
                or ((not allow_active or name != role)
                    and list(root.glob(key + '-*.active.json')))):
            raise RuntimeError('Cannot switch a single-GPU deployment with an unresolved request')
        proof = validate_receipt(service['ownership'])
        if proof['endpoint'] != service['endpoint'] or proof['model'] != service['model']:
            raise ValueError('Single-GPU ownership differs from deployment')
        launch = json.loads(Path(json.loads(Path(service['ownership']).read_text())['spec_path']).read_text())
        if launch['gpu'] != spec['gpu'] or launch['uuid'] != spec['uuid']:
            raise ValueError('Single-GPU service uses a different physical GPU')
        if '--enable-sleep-mode' not in launch['command']:
            raise ValueError('Single-GPU service was not launched with sleep mode')


def wait_memory(spec):
    """Under the exclusive lease, verify that the filler actually released VRAM."""
    minimum = spec.get('wake_min_free_mib')
    if minimum is None:
        return None
    from infra import PreDispatchError
    deadline = time.monotonic() + spec.get('wake_memory_timeout', 120)
    while True:
        free = int(subprocess.check_output(['nvidia-smi', '-i', spec['uuid'],
            '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
        holder_mib = 0
        directory = spec.get('reservation_dir')
        status = Path(directory)/'reservation-status.json' if directory else None
        if status and status.exists():
            pid = json.loads(status.read_text())['pid']
            rows = subprocess.check_output(['nvidia-smi', '-i', spec['uuid'],
                '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True)
            holder_mib = sum(int(x.split(',')[1]) for x in rows.splitlines()
                             if int(x.split(',')[0]) == pid)
        observation = {'free_mib': free, 'required_mib': minimum, 'holder_mib': holder_mib}
        if directory:
            (Path(directory)/'wake-memory-check.json').write_text(json.dumps(observation))
        if free >= minimum and holder_mib <= 512:
            return observation
        if time.monotonic() >= deadline:
            raise PreDispatchError('Insufficient released GPU memory before wake: ' + str(observation))
        time.sleep(1)


def check_student_memory(spec, *, before_wake=False):
    """Reject unowned CUDA users and preserve workspace for Student prefill."""
    minimum = spec.get('student_free_floor_mib')
    if minimum is None:
        return
    from controller.seed_service import alive
    from infra import PreDispatchError
    allowed = {p['pid'] for p in spec.get('gpu_coexisting_processes', []) if alive(p)}
    for service in spec['roles'].values():
        allowed.add(json.loads(Path(service['ownership']).read_text())['supervisor']['pid'])
    command = ['nvidia-smi', '-i', spec['uuid']]
    try:
        rows = subprocess.check_output(command + ['--query-compute-apps=pid',
            '--format=csv,noheader,nounits'], text=True, timeout=10)
        free = int(subprocess.check_output(command + ['--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True, timeout=10).strip())
        foreign = []
        for row in rows.splitlines():
            pid = int(row)
            ancestor = pid
            while ancestor > 1 and ancestor not in allowed:
                try:
                    stat = (Path('/proc') / str(ancestor) / 'stat').read_text()
                    ancestor = int(stat.split(') ', 1)[1].split()[1])
                except FileNotFoundError:
                    break
            if ancestor not in allowed:
                foreign.append(pid)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise PreDispatchError(f'Unable to check Student GPU admission: {exc}') from exc
    required = max(minimum, spec.get('wake_min_free_mib', 0)) if before_wake else minimum
    if foreign or free < required:
        raise PreDispatchError(f'Student GPU unavailable: free={free} MiB, '
                               f'required={required} MiB, unowned CUDA PIDs={foreign}')


def activate(spec, role):
    """Caller holds the exclusive memory lease; all requests have drained."""
    validate_services(spec, role)
    other = 'teacher' if role == 'student' else 'student'
    started = time.time()
    events = []
    if not sleeping(spec['roles'][other]['endpoint']):
        transition(spec['roles'][other]['endpoint'], 'sleep')
        events.append('sleep_' + other)
    if sleeping(spec['roles'][role]['endpoint']):
        wait_memory(spec)
        if role == 'student':
            check_student_memory(spec, before_wake=True)
        transition(spec['roles'][role]['endpoint'], 'wake_up')
        events.append('wake_' + role)
    return {'role': role, 'actions': events, 'started_at': started,
            'seconds': time.time() - started}


@contextmanager
def inference_access(role, *, exclusive=False):
    if os.environ.get('DECICO_RSI_BACKFILL_SPEC'):
        from modeling.backfill_resource import inference_access as backfill_access
        with backfill_access(role, exclusive=exclusive):
            yield
        return
    configured = os.environ.get('DECICO_RSI_SINGLE_GPU_SPEC')
    if not configured:
        yield
        return
    import fcntl
    from project_paths import output_path
    path = output_path(configured)
    spec = json.loads(path.read_text())
    from modeling import client
    expected = client.AGENT_API_BASE if role == 'student' else client.DATA_API_BASE
    if spec['roles'][role]['endpoint'].rstrip('/') != expected.rstrip('/'):
        raise ValueError('Single-GPU deployment differs from the configured endpoint')
    lock = output_path(spec['lock'])
    events = output_path(spec['events'])
    deadline = time.monotonic() + 1800
    def acquire(handle, operation):
        while True:
            from modeling.episode_budget import remaining
            remaining()
            try:
                fcntl.flock(handle, operation | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Timed out waiting for the single-GPU inference lease')
                time.sleep(.1)
    # The gate serializes admissions and switches, while shared request leases
    # let the active model serve its workers simultaneously.
    # A switch holds the gate while draining readers, preventing starvation.
    # Training holds this gate exclusively throughout its acquire/release hooks
    # and subprocess lifetime. Hooks must never race with shared inference.
    training = Path(spec.get('training_lock', str(lock) + '.training'))
    with training.open('a') as train, lock.with_suffix('.gate.lock').open('a') as gate, lock.open('a') as handle:
        acquire(train, fcntl.LOCK_SH)
        acquire(gate, fcntl.LOCK_EX)
        # Keep compatibility with deployments explicitly enabling Student only.
        shared = (not exclusive and (spec.get('concurrent_requests') is True
                  or role == 'student' and spec.get('concurrent_student') is True))
        acquire(handle, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            other = 'teacher' if role == 'student' else 'student'
            ready = (shared and not sleeping(spec['roles'][role]['endpoint'])
                     and sleeping(spec['roles'][other]['endpoint']))
            if ready:
                validate_services(spec, role, allow_active=True)
            else:
                if shared:
                    fcntl.flock(handle, fcntl.LOCK_UN)
                    acquire(handle, fcntl.LOCK_EX)
                try:
                    record = activate(spec, role)
                except (httpx.HTTPError, TimeoutError) as exc:
                    from infra import PreDispatchError
                    raise PreDispatchError('Model activation failed before completion dispatch: ' + repr(exc)) from exc
                if record['actions']:
                    with events.open('a') as log:
                        log.write(json.dumps(record) + '\n')
                if shared:
                    acquire(handle, fcntl.LOCK_SH)
            if role == 'student':
                check_student_memory(spec)
        finally:
            fcntl.flock(gate, fcntl.LOCK_UN)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
