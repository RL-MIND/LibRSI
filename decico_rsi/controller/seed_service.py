"""Lease only authorized, idle GPUs; own and reap temporary Student replicas."""
import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from common import BASE_MODEL, BASE_MODEL_NAME, read_json, write_json
from project_paths import RUNTIME_ROOT, RESOURCE_ROOT, PROJECT_ROOT, child_environment, output_path


def inventory():
    command = ['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
               '--format=csv,noheader,nounits']
    rows = subprocess.check_output(command, text=True, timeout=10)
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                '--format=csv,noheader,nounits'], text=True, timeout=10)
    result = []
    for line in rows.splitlines():
        index, uuid, free, utilization = [s.strip() for s in line.split(',')]
        result.append({'index': int(index), 'uuid': uuid, 'free_mib': int(free),
                       'utilization': int(utilization)})
    from controller.gpu_reservation import verified_guards
    guards = verified_guards(result)
    busy = {fields[0].strip() for line in processes.splitlines() if ',' in line
            for fields in [line.split(',')]
            if (fields[0].strip(),int(fields[1].strip())) not in guards}
    for row in result:
        row['has_process'] = row['uuid'] in busy
    return result


def eligible(rows, settings):
    allowed = set(settings.get('allowed_gpus', []))
    if settings.get('auto_discover') and not allowed:
        allowed = {r['index'] for r in rows}
    for variable in ('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES'):
        mask = os.environ.get(variable)
        if mask is not None and mask not in ('all','void'):
            tokens = {v.strip() for v in mask.split(',')}
            allowed &= {r['index'] for r in rows if str(r['index']) in tokens or r['uuid'] in tokens}
    excluded = set(settings.get('excluded_gpus', [])) | set(settings.get('primary_gpus', []))
    minimum = int(settings.get('min_free_memory_mb', 76000))
    return [r for r in rows if r['index'] in allowed - excluded and not r['has_process']
            and r['free_mib'] >= minimum and r['utilization'] <= 5]


def identity(pid):
    if sys.platform == 'darwin':
        result = subprocess.check_output(['ps','-p',str(pid),'-o','lstart=','-o','uid='],text=True).strip()
        if not result: raise ProcessLookupError(pid)
        return {'pid':pid,'start':result,'platform':'darwin'}
    path = Path('/proc') / str(pid)
    fields = (path / 'stat').read_text().split(') ', 1)[1].split()
    return {'pid': pid, 'start': fields[19], 'uid': path.stat().st_uid}


def alive(item):
    try:
        if item.get('platform') == 'darwin':
            return identity(item['pid']) == item
        fields = (Path('/proc') / str(item['pid']) / 'stat').read_text().split(') ', 1)[1].split()
        return fields[0] != 'Z' and identity(item['pid']) == item
    except (OSError, subprocess.SubprocessError):
        return False


def healthy(port, model, context):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{port}/v1/models', timeout=2) as response:
            return any(r['id'] == model and r.get('max_model_len') == context
                       for r in json.load(response)['data'])
    except Exception:
        return False


def service_environment(spec):
    env = child_environment()
    env['CUDA_VISIBLE_DEVICES'] = spec.get('uuid') or str(spec['gpu'])
    if any(entry in spec['command'] for entry in ('vllm.entrypoints.openai.api_server', 'modeling.vllm_entry')):
        # vLLM 0.17.1's NVML mapping parses numeric ordinals. Recheck physical
        # identity immediately before converting our UUID lease into that API.
        if not spec.get('uuid') or not any(row['index'] == spec['gpu'] and row['uuid'] == spec['uuid']
                                          for row in inventory()):
            raise ValueError('vLLM physical GPU identity changed before launch')
        env['CUDA_VISIBLE_DEVICES'] = str(spec['gpu'])
        env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if 'modeling.vllm_entry' in spec['command']:
        command = spec['command']
        receipt_dir = output_path(spec['gdn_receipt_dir'])
        receipt_dir.mkdir(parents=True, exist_ok=True)
        env.update(RSI_GDN_PREFILL_BACKEND=spec['gdn_backend'],
            RSI_GDN_MODEL_PATH=command[command.index('--model')+1],
            RSI_GDN_MODEL_NAME=command[command.index('--served-model-name')+1],
            RSI_GDN_RECEIPT_DIR=str(receipt_dir), RSI_GDN_SERVICE_ENDPOINT=spec['service']['endpoint'])
    env['VLLM_ALLOW_RUNTIME_LORA_UPDATING'] = 'True'
    # Native libraries may not emit Python audit events. Override their write
    # settings before launch, including an inherited external logging config.
    rpc = output_path(RUNTIME_ROOT/'ipc'); rpc.mkdir(parents=True, exist_ok=True)
    env['VLLM_RPC_BASE_PATH'] = str(rpc.relative_to(PROJECT_ROOT))
    for variable, relative in {'RAY_TMPDIR': 'ray', 'VLLM_TORCH_PROFILER_DIR': 'profiler'}.items():
        path = output_path(RUNTIME_ROOT/'service-native'/relative)
        path.mkdir(parents=True, exist_ok=True)
        env[variable] = str(path)
    env.pop('VLLM_LOGGING_CONFIG_PATH', None)
    return env


def serve(spec_path):
    """A separate supervisor survives controller death long enough to reap its GPU group."""
    spec = read_json(spec_path)
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    env = service_environment(spec)
    from librsi.deployment import shared_lease_fds
    shared_fds=shared_lease_fds()
    with output_path(spec['log'], label='supervised child log').open('a') as log:
        child = subprocess.Popen(spec['command'], env=env, cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,pass_fds=shared_fds)
    try:
        if spec.get('service') is not None:
            from controller.service_admission import publish
            publish(spec_path, spec, child)
        while not stopping and alive(spec['owner']) and child.poll() is None:
            time.sleep(.5)
    finally:
        # Even an API process that already exited may have engine children in
        # its private process group. Never leave those holding a leased GPU.
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        if child.poll() is None:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    return child.returncode or 0


def serving_command(port, context, *, model=None, model_name=None, gdn_backend=None,
                    gpu_memory_utilization=0.90, enable_lora=True):
    if not 0 < gpu_memory_utilization < 1:
        raise ValueError('gpu_memory_utilization must be between zero and one')
    from modeling.student import PROFILES
    from modeling.teacher import DEFAULT as TEACHER
    name = model_name or BASE_MODEL_NAME
    if name not in {*PROFILES, TEACHER}:
        raise ValueError('Unsupported fixed experiment model: ' + str(name))
    backend = gdn_backend or os.environ.get('DECICO_RSI_TEACHER_GDN_BACKEND' if name == TEACHER
                                           else 'DECICO_RSI_STUDENT_GDN_BACKEND', 'fla')
    if backend not in ('original', 'fla'): raise ValueError('Invalid GDN backend')
    profile = PROFILES.get(name, {'tool_call_parser': 'qwen3_coder', 'language_model_only': True})
    command = [os.environ.get('RSI_SERVE_PY', sys.executable), '-m',
                'modeling.vllm_entry', '--model', str(model or BASE_MODEL),
                '--served-model-name', model_name or BASE_MODEL_NAME, '--host', '127.0.0.1', '--port', str(port),
                '--dtype', 'bfloat16', '--max-model-len', str(context),
                '--gpu-memory-utilization', f'{gpu_memory_utilization:.2f}', '--max-num-seqs', '8',
                '--max-num-batched-tokens', '2048',
                '--enable-auto-tool-choice', '--tool-call-parser', profile['tool_call_parser'],
                '--enforce-eager',
                '--worker-extension-cls', 'modeling.gdn_worker.WorkerExtension']
    if enable_lora:
        command.extend(['--enable-lora', '--max-loras', '1', '--max-cpu-loras', '8',
                        '--max-lora-rank', '16'])
    if profile['language_model_only']:command.append('--language-model-only')
    return command


@contextlib.contextmanager
def replicas(config, directory, count):
    """No free eligible device is a serial fallback, never a reason to evict a process."""
    directory = output_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    settings = config.get('parallel_evaluation', {})
    owned, locks, endpoints, notes = [], [], [], []
    try:
        if not sys.platform.startswith('linux') or not (settings.get('allowed_gpus') or settings.get('auto_discover')):
            yield endpoints, ['No authorized spare GPU backend']
            return
        import fcntl
        try:
            candidates = eligible(inventory(), settings)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            yield endpoints, ['GPU inspection unavailable: ' + str(exc)]
            return
        for gpu in candidates:
            if len(endpoints) >= count:
                break
            lock_root = output_path(RESOURCE_ROOT / 'parallel-gpu-leases')
            lock_root.mkdir(parents=True, exist_ok=True)
            lock = (lock_root / f"gpu-{gpu['index']}.lock").open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            locks.append(lock)
            time.sleep(.2)
            try:
                current = eligible(inventory(), settings)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                notes.append('GPU recheck unavailable: ' + str(exc))
                break
            if not any(r['index'] == gpu['index'] and r['uuid'] == gpu['uuid'] for r in current):
                notes.append(f"GPU {gpu['index']} became busy or changed physical identity")
                continue
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', 0))
                port = probe.getsockname()[1]
            context = config['serving_requirements']['student']['max_model_len']
            from modeling.architecture import validate_weights
            validate_weights(BASE_MODEL, BASE_MODEL_NAME)
            backend = config['serving_backend']['student_gdn_prefill']
            command = serving_command(port, context, gdn_backend=backend)
            spec_path = directory / f"gpu-{gpu['index']}-{time.time_ns()}.json"
            write_json(spec_path, {'owner': identity(os.getpid()), 'gpu': gpu['index'],
                'uuid': gpu['uuid'], 'command': command, 'log': str(spec_path.with_suffix('.log')),
                'gdn_backend': backend, 'gdn_receipt_dir': str(spec_path.with_suffix('.gdn-workers')),
                'service': {'endpoint': f'http://127.0.0.1:{port}/v1', 'model': BASE_MODEL_NAME}})
            with spec_path.with_suffix('.supervisor.log').open('x') as log:
                proc = subprocess.Popen([sys.executable, '-B', '-m',
                    'controller.seed_service', str(spec_path)], env=child_environment(),
                    cwd=Path(__file__).resolve().parents[1], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    pass_fds=(lock.fileno(),))
            owned.append(proc)
            deadline = time.monotonic() + int(settings.get('startup_timeout_seconds', 1200))
            while proc.poll() is None and time.monotonic() < deadline:
                from controller.service_admission import validate_receipt
                try:
                    validate_receipt(spec_path.with_suffix('.ownership.json'))
                    owned_listener = True
                except (OSError, ValueError):
                    owned_listener = False
                if owned_listener and healthy(port, BASE_MODEL_NAME, context):
                    endpoints.append(f'http://127.0.0.1:{port}/v1')
                    break
                time.sleep(1)
            else:
                # Failed admission never sends evaluation tasks to the replica.
                notes.append(f"GPU {gpu['index']} replica did not become ready; see {spec_path}")
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=40)
        yield endpoints, notes
    finally:
        for proc in owned:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=40)
        for lock in locks:
            lock.close()


if __name__ == '__main__':
    raise SystemExit(serve(sys.argv[1]))
