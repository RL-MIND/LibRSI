"""Deployment-only admission for inference backfilling a reserved training GPU.

The daemon holds a shared training lease while its service is awake. It closes
this admission gate, drains readers, sleeps vLLM, then releases that lease.
Existing trainers therefore need no code or environment changes.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import threading
import time

_local = threading.local()


@contextmanager
def inference_access(role, *, exclusive=False):
    from project_paths import output_path
    from controller.seed_service import alive
    from infra import PreDispatchError
    if role != 'student':
        raise PreDispatchError('Backfill deployment permits Student calls only')
    spec = json.loads(output_path(os.environ['DECICO_RSI_BACKFILL_SPEC']).read_text())
    if (spec['endpoint'].rstrip('/') != os.environ['DECICO_RSI_API_BASE'].rstrip('/')
            or spec['training_lock'] != os.environ['DECICO_RSI_TRAIN_LOCK']):
        raise PreDispatchError('Backfill deployment resource identity differs')
    if getattr(_local, 'depth', 0):
        _local.depth += 1
        try:
            yield
        finally:
            _local.depth -= 1
        return
    queued = time.monotonic()
    with output_path(spec['gate']).open('a') as gate:
        while True:
            status = json.loads(output_path(spec['status']).read_text())
            if not alive(spec['owner']) or time.time() - status['heartbeat'] > 60:
                raise PreDispatchError('Backfill GPU guardian is unavailable')
            try:
                fcntl.flock(gate, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - queued > 12 * 3600:
                    raise PreDispatchError('Backfill training wait exceeded 12 hours before dispatch')
                time.sleep(.1)
        status = json.loads(output_path(spec['status']).read_text())
        if status['phase'] != 'inference_ready' or not alive(spec['owner']):
            raise PreDispatchError('Backfill admission opened without an awake owned service')
        _local.depth = 1
        try:
            yield
        finally:
            _local.depth = 0
            fcntl.flock(gate, fcntl.LOCK_UN)
