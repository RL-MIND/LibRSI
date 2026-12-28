"""Ordered resource leases, retained by experiment children after launcher death."""
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import socket
import threading
import time

from common import digest, write_json

_guard = threading.RLock()
FD_ENV = 'RSI_RESOURCE_LOCK_FDS'


def inherited_fds():
    """Pass all leases through every subprocess boundary (including branches)."""
    values = list(json.loads(os.environ.get(FD_ENV, '{}')).values())
    values += [int(os.environ[key]) for key in
               ('RSI_SERVICE_LOCK_FD', 'RSI_RECURSIVE_LOCK_FD') if key in os.environ]
    return tuple(sorted(set(values)))


def single_gpu_resources(uuid, endpoints):
    from controller.service_lease import endpoint_key
    # Individual keys, never one hash of the entire set: partial overlap matters.
    resources = [{'gpu_uuid': uuid}]
    for endpoint in endpoints:
        key = endpoint_key(endpoint)
        resources.append({'service_origin': [key[1], key[2]]})
        # Retain interoperability with existing schema-2 suite Student leases.
        resources.append({'student_endpoint': key})
    return resources


@contextmanager
def resource_lease(resources, output=None):
    from project_paths import RESOURCE_ROOT, output_path
    root = output_path(RESOURCE_ROOT / 'resource-locks')
    root.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    admission = root / (digest(host)[:20] + '.lock')
    paths = sorted({root / (digest([host, item])[:20] + '.lock') for item in resources})
    requested = [(admission, fcntl.LOCK_SH), *[(p, fcntl.LOCK_EX) for p in paths]]
    marker = output_path(Path(output) / 'service-lease.json') if output is not None else None
    record = {'mode': 'exclusive_resource_set', 'resource_scope': resources,
              'paths': [str(p) for p, _ in requested], 'pid': os.getpid(), 'host': host,
              'status': 'waiting', 'resource_wait_seconds': 0.0}
    started = time.monotonic()
    with _guard, ExitStack() as stack:
        prior = os.environ.get(FD_ENV)
        descriptors = json.loads(prior or '{}')
        try:
            for path, operation in requested:
                path = output_path(path, label='resource lock')
                record['waiting_for'] = str(path)
                if marker:
                    write_json(marker, record)
                descriptor = descriptors.get(str(path))
                inherited = False
                if descriptor is not None:
                    try:
                        actual, expected = os.fstat(descriptor), path.stat()
                        if (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino):
                            fcntl.flock(descriptor, operation | fcntl.LOCK_NB)
                            inherited = True
                    except OSError:
                        pass
                if not inherited:
                    handle = stack.enter_context(path.open('a+'))
                    descriptor = handle.fileno()
                    fcntl.flock(descriptor, operation)
                os.set_inheritable(descriptor, True)
                descriptors[str(path)] = descriptor
            os.environ[FD_ENV] = json.dumps(descriptors)
            record.update(status='active', waiting_for=None,
                          resource_wait_seconds=time.monotonic() - started)
            active = time.monotonic()
            if marker:
                write_json(marker, record)
            yield record
        finally:
            if record['status'] == 'active':
                record.update(status='released', active_wall_seconds=time.monotonic() - active)
            else:
                record.update(status='aborted', resource_wait_seconds=time.monotonic() - started)
            if marker:
                write_json(marker, record)
            if prior is None:
                os.environ.pop(FD_ENV, None)
            else:
                os.environ[FD_ENV] = prior
            # Close, never LOCK_UN: inherited children still own these leases.
