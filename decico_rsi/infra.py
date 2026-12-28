"""Infrastructure-failure isolation (修改A).

Error classification discipline (preserved across the runtime refactor and
restored here): an infrastructure failure is NEVER a candidate judgment and
NEVER enters the bandit's reward signal. r2-r5 evidence: the model arm was
punished five times for GPU OOM / subprocess crashes (mean reward -0.0056)
which taught the operator selector to avoid the model arm — the opposite of
the experiment's goal.

Classification is by stable error signatures in subprocess logs and exception
text. Unknown training failures pause for inspection; only structured health
verdicts count as candidate failures.
"""
import subprocess
import time


class InfraError(RuntimeError):
    """Infrastructure failure: retried once, then PAUSED_RESOURCE; never a
    bandit-punishable event."""


class PreDispatchError(InfraError):
    """Model admission failed before any completion was dispatched."""


class InspectionRequired(InfraError):
    """State or artifacts need inspection; automatic restart is unsafe."""



class EndpointQuarantined(InspectionRequired):
    """A dispatched completion has an unknown outcome; never resubmit blindly."""


# Substrings matched case-sensitively against subprocess logs / error text.
# Deliberately narrow: no 'timed out' (task timeouts are per-episode results,
# handled upstream in evaluation.runner), no generic 'error'.
INFRA_SIGNATURES = (
    'TrainingDeviceError:',
    'CUDA out of memory',
    'CUDA error',
    'CUDA initialization',
    'torch.OutOfMemoryError',
    'std::bad_alloc',
    'Connection refused',
    'Connection reset',
    'Connection errored',
    'RemoteProtocolError',
    'HTTPConnectionPool',
    'Operation not supported (os error 95)',
    'StoragePreflightError:',
    'Input/output error',   # EIO on /mnt checkpoints (observed 3x on 2026-09-20)
    'Errno 5',
    'No space left',
    'Resource temporarily unavailable',
    'symbol lookup error',
    'ImportError: libcuda',
)


def looks_like_infra(text):
    """True if the text carries a known infrastructure-failure signature."""
    if not text:
        return False
    return any(signature in text for signature in INFRA_SIGNATURES)


def gpu_free_memory():
    """[(gpu_index, free_mib), ...] from nvidia-smi. Raises InfraError when the
    query itself fails (driver down / nvidia-smi missing): training must not
    be spawned blind."""
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise InfraError(f'nvidia-smi failed: {exc!r}') from exc
    if out.returncode != 0:
        raise InfraError(f'nvidia-smi rc={out.returncode}: {out.stderr[:300]}')
    gpus = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 3:
            continue
        try:
            index, used, total = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        gpus.append((index, total - used))
    if not gpus:
        raise InfraError('nvidia-smi returned no GPUs')
    return gpus


def wait_for_gpu(min_free_mib=60000, wait_minutes=30, poll_seconds=60, log=None,
                 gpu_index=None):
    """Pick the GPU with the most free memory, provided it has at least
    min_free_mib free; otherwise back off and re-check until the deadline,
    then raise InfraError (the run pauses instead of training into a
    co-tenant's allocation — r4 it13/it14 both died this way)."""
    deadline = time.monotonic() + wait_minutes * 60
    while True:
        gpus = gpu_free_memory()
        eligible = [g for g in gpus if g[1] >= min_free_mib
                    and (gpu_index is None or g[0] == gpu_index)]
        if eligible:
            best = max(eligible, key=lambda g: g[1])
            if log:
                log(f'training GPU {best[0]} with {best[1]} MiB free')
            return best[0]
        if time.monotonic() >= deadline:
            raise InfraError(
                f'no GPU with >= {min_free_mib} MiB free after {wait_minutes} '
                f'minutes; free memory now: {gpus}')
        if log:
            log(f'waiting for a training GPU (>= {min_free_mib} MiB): {gpus}')
        time.sleep(poll_seconds)
