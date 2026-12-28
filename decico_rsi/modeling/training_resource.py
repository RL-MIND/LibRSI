"""Optional deployment resource lease, acquired before GPU admission.

The hook never changes learning settings. A deployment may temporarily move a
Teacher off the training GPU and restore it before downstream evaluation.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import uuid

from infra import InfraError
from project_paths import PROJECT_ROOT, child_environment, output_path


def _call(command, request):
    env = child_environment()
    env['DECICO_RSI_RESOURCE_HOOK_CHILD'] = '1'
    try:
        result = subprocess.run(command, input=json.dumps(request), text=True,
                                capture_output=True, timeout=1800,
                                cwd=PROJECT_ROOT, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise InfraError('Training resource hook failed: ' + repr(exc)) from exc
    if result.returncode:
        raise InfraError('Training resource hook failed: ' + result.stderr[-4000:] + result.stdout[-4000:])
    try:
        reply = json.loads(result.stdout)
    except ValueError as exc:
        raise InfraError('Training resource hook returned invalid JSON') from exc
    if reply.get('status') != 'ok' or reply.get('lease_id') != request['lease_id']:
        raise InfraError('Training resource hook returned the wrong lease')


@contextmanager
def _external_resource(output):
    raw = os.environ.get('DECICO_RSI_TRAIN_RESOURCE_COMMAND')
    if not raw:
        yield lambda pid: None
        return
    try:
        command = json.loads(raw)
        if not isinstance(command, list) or not command or not all(isinstance(s, str) and s for s in command):
            raise ValueError('expected a nonempty command argument list')
    except ValueError as exc:
        raise InfraError('Invalid DECICO_RSI_TRAIN_RESOURCE_COMMAND') from exc
    request = {'lease_id': uuid.uuid4().hex, 'owner_pid': os.getpid(),
               'output': str(output_path(output, label='training resource output'))}
    # Always attempt release: acquisition may have stopped the Teacher before a
    # transport or health failure. Deployment hooks must make release idempotent.
    try:
        _call(command, {**request, 'action': 'acquire'})
        def register(pid):
            _call(command, {**request, 'action': 'register_child', 'child_pid': pid})
        yield register
    finally:
        _call(command, {**request, 'action': 'release'})


@contextmanager
def training_resource(output):
    """Hold one OS lock throughout training; independent seeds never overlap it."""
    raw = os.environ.get('DECICO_RSI_TRAIN_LOCK')
    if not raw:
        with _external_resource(output) as register:
            yield register
        return
    import fcntl
    import time
    lock = output_path(raw, label='shared training lease')
    lock.parent.mkdir(parents=True, exist_ok=True)
    wait = float(os.environ.get('DECICO_RSI_TRAIN_LOCK_WAIT_SECONDS', '14400'))
    import math
    if not math.isfinite(wait) or wait <= 0:
        raise InfraError('Shared training GPU lease wait must be finite and positive')
    deadline = time.monotonic() + wait
    with lock.open('a') as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise InfraError('Shared training GPU lease timed out')
                time.sleep(.2)
        try:
            with _external_resource(output) as register:
                yield register
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
