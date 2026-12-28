"""Single-GPU training admission and placement checks; never inference offload."""
import json
import math
import time
from pathlib import Path

from infra import InfraError

MIB = 1024 ** 2
DEFAULT_RESERVE_MIB = 8192


def memory_requirement(base, minimum_mib=60000, reserve_mib=DEFAULT_RESERVE_MIB):
    """Conservative on-disk weight size plus configurable training headroom."""
    if minimum_mib <= 0 or reserve_mib <= 0:
        raise ValueError('GPU minimum and training reserve must be positive')
    base = Path(base)
    index = base / 'model.safetensors.index.json'
    if index.is_file():
        size = json.loads(index.read_text()).get('metadata', {}).get('total_size')
    elif (base / 'model.safetensors').is_file():
        size = (base / 'model.safetensors').stat().st_size
    else:
        raise ValueError('Cannot determine training weight size: ' + str(base))
    # Some exporters serialize an integral byte count as a JSON float.
    if type(size) is float and math.isfinite(size) and size.is_integer():
        size = int(size)
    if type(size) is not int or size <= 0:
        raise ValueError('Model index lacks positive metadata.total_size')
    return max(int(minimum_mib), math.ceil(size / MIB) + int(reserve_mib))


def wait_for_local_gpu(cuda, required_mib, wait_minutes=30, poll_seconds=30, report=None):
    """Recheck logical cuda:0 in the trainer, after the parent selected a GPU."""
    if not math.isfinite(wait_minutes) or wait_minutes < 0 or poll_seconds <= 0:
        raise ValueError('Invalid GPU wait budget')
    if cuda.device_count() != 1:
        raise InfraError('TrainingDeviceError: expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    cuda.set_device(0)
    deadline = time.monotonic() + wait_minutes * 60
    while True:
        free, total = cuda.mem_get_info(0)
        state = {'stage': 'gpu_ready' if free >= required_mib * MIB else 'waiting_for_gpu',
                 'logical_device': 'cuda:0', 'free_mib': free // MIB,
                 'total_mib': total // MIB, 'required_mib': required_mib}
        if report:
            report(state)
        if total < required_mib * MIB:
            raise InfraError('TrainingDeviceError: GPU total memory is below the training requirement')
        if free >= required_mib * MIB:
            return state
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise InfraError('TrainingDeviceError: GPU memory wait exhausted; ' + str(state))
        time.sleep(min(poll_seconds, remaining))


def assert_single_gpu(model):
    """Reject CPU/meta tensors, foreign GPUs and any active offload hook."""
    bad = []
    counts = {}
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        device = str(tensor.device)
        counts[device] = counts.get(device, 0) + tensor.numel()
        if tensor.device.type != 'cuda' or tensor.device.index != 0:
            bad.append(name + ':' + device)
    device_map = getattr(model, 'hf_device_map', {})
    for name, device in device_map.items():
        if str(device) not in ('0', 'cuda:0'):
            bad.append('device_map:' + name + ':' + str(device))
    def offloads(hook):
        return bool(getattr(hook, 'offload', False)) or any(
            offloads(h) for h in getattr(hook, 'hooks', ()))
    for name, module in model.named_modules():
        if offloads(getattr(module, '_hf_hook', None)):
            bad.append('offload_hook:' + name)
    if bad:
        raise InfraError('TrainingDeviceError: full cuda:0 residency required: ' + repr(bad[:20]))
    return {'device_map': {k: str(v) for k, v in device_map.items()},
            'tensor_elements_by_device': counts, 'offload': False}


def load_single_gpu(loader, base, dtype):
    model = loader.from_pretrained(base, torch_dtype=dtype, device_map={'': 0})
    assert_single_gpu(model)
    return model
