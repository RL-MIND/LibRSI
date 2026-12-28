"""Coordinate Teacher reads with training/resource hooks across seed processes."""
from contextlib import contextmanager
import fcntl
import math
import os
import time
from infra import InfraError
from project_paths import output_path


@contextmanager
def teacher_access():
    raw = os.environ.get('DECICO_RSI_TRAIN_LOCK')
    # The resource hook may verify its own restored Teacher while holding the
    # exclusive lease. Only that explicitly marked child bypasses the read lock.
    if not raw or os.environ.get('DECICO_RSI_RESOURCE_HOOK_CHILD') == '1':
        yield
        return
    path = output_path(raw, label='Teacher/training resource lease')
    path.parent.mkdir(parents=True, exist_ok=True)
    wait = float(os.environ.get('DECICO_RSI_TRAIN_LOCK_WAIT_SECONDS','51000'))
    if not math.isfinite(wait) or wait <= 0:
        raise InfraError('Teacher resource lease wait must be finite and positive')
    deadline = time.monotonic()+wait
    with path.open('a') as handle:
        while True:
            try:
                fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic()>=deadline:
                    raise InfraError('Teacher/training resource lease timed out')
                time.sleep(.2)
        try:
            yield
        finally:
            fcntl.flock(handle,fcntl.LOCK_UN)
