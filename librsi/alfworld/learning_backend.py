"""Serial inference/training on one explicitly selected free GPU, separate from BFCL."""
import contextlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from .campaign import ROOT
from .env import WorkerEnvironment
from .io import digest, read, sha256, write


def child_environment(gpu, model, base):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(ROOT), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
               DECICO_RSI_MODEL_NAME=model, DECICO_RSI_STUDENT_MODEL=model, DECICO_RSI_BASE_MODEL=base)
    for key in tuple(env):
        if key.endswith('_TRAIN_RESOURCE_COMMAND') or key.startswith('DECICO_RSI_SINGLE_GPU'):
            env.pop(key)
    return env


def prepared_worker():
    """Import the model implementation while the keeper still holds idle VRAM."""
    import sys
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
        base = os.environ['DECICO_RSI_BASE_MODEL']
        config = AutoConfig.from_pretrained(base, local_files_only=True)
        AutoTokenizer.from_pretrained(base, local_files_only=True)
        # Resolve lazy model imports before releasing the GPU, without constructing weights.
        model_class = AutoModelForCausalLM._model_mapping[type(config)]
    print(json.dumps({'prepared': True}), flush=True)
    from .model_worker import main
    main()


def gpu_query(fields, kind='gpu'):
    return subprocess.check_output(['nvidia-smi', '--query-' + kind + '=' + fields,
                                    '--format=csv,noheader,nounits'], text=True, timeout=10)


def compute_pids(uuid):
    return {int(pid) for device, pid in (line.split(',') for line in
            gpu_query('gpu_uuid,pid', 'compute-apps').splitlines()) if device.strip() == uuid}


def reservation(uuid):
    """Admit only the explicitly named, live, project-owned CUDA keeper."""
    receipt = os.environ.get('LIBRSI_ALFWORLD_GPU_RESERVATION')
    if not receipt:
        return None, set()
    from controller.seed_service import alive
    from project_paths import output_path
    spec = read(output_path(receipt))
    directory = output_path(spec['directory'])
    keeper = spec['keeper']
    if (spec['gpu_uuid'] != uuid or keeper['uid'] != os.getuid() or not alive(keeper)
            or not (directory/'persistent-reservation.json').is_file()):
        raise RuntimeError('ALFWorld GPU reservation identity changed')
    argv = (Path('/proc') / str(keeper['pid']) / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    if argv[-2:] != [os.fsencode(directory/'gpu_reservation.py'), os.fsencode(directory)]:
        raise RuntimeError('ALFWorld GPU reservation command changed')
    return directory, {keeper['pid']}


@contextlib.contextmanager
def gpu_window(uuid, *, training=False):
    """Keep the CUDA anchor while yielding filler blocks to one model process."""
    directory, allowed = reservation(uuid)
    if directory is None:
        yield
        return
    import fcntl
    permitted = allowed | ({os.getpid()} if training else set())
    pause = directory/'startup.pause'
    while True:
        reservation(uuid)  # Verify that the same keeper is still alive on every retry.
        observed = compute_pids(uuid)
        if not allowed <= observed:
            raise RuntimeError('ALFWorld GPU keeper CUDA context is missing: ' + repr(sorted(observed)))
        if observed <= permitted:
            with (directory/'memory.lock').open('a') as lock:
                deadline = time.monotonic() + 30
                pause.touch(exist_ok=False)
                try:
                    while True:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                raise RuntimeError('ALFWorld GPU keeper did not yield filler blocks')
                            time.sleep(.05)
                finally:
                    pause.unlink()
                observed = compute_pids(uuid)
                if allowed <= observed <= permitted:
                    write(directory/'alfworld-handoff.json', {'status': 'admitted', 'time': time.time(),
                          'gpu_uuid': uuid, 'compute_pids': sorted(observed)})
                    yield
                    return
        # Release the lock before waiting so the keeper can refill idle memory.
        write(directory/'alfworld-handoff.json', {'status': 'waiting_for_gpu', 'time': time.time(),
              'gpu_uuid': uuid, 'keeper_pids': sorted(allowed), 'compute_pids': sorted(observed)})
        time.sleep(5)


def acquire_training_gpu(base):
    """Transfer VRAM only after the trainer has prepared its CPU datasets."""
    uuid = os.environ.get('LIBRSI_ALFWORLD_TRAIN_GPU')
    if not uuid:
        return
    import atexit
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(base, local_files_only=True)
    model_class = AutoModelForCausalLM._model_mapping[type(config)]
    lease = contextlib.ExitStack()
    lease.enter_context(gpu_window(uuid, training=True))
    atexit.register(lease.close)


@contextlib.contextmanager
def claim_gpu(gpu, directory):
    import fcntl
    devices = [line.split(', ') for line in gpu_query('index,uuid').strip().splitlines()]
    matches = [uuid for index, uuid in devices if gpu in (index, uuid)]
    if len(matches) != 1:
        raise ValueError('Choose one explicit GPU index or UUID')
    uuid = matches[0]
    lock = ROOT / '.runtime/alfworld-gpu-locks' / (uuid + '.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('GPU is already reserved by another ALFWorld job') from exc
        _, allowed = reservation(uuid)
        if compute_pids(uuid) != allowed:
            raise RuntimeError('Selected GPU already has compute processes; no experiment started')
        write(Path(directory) / 'gpu-claim.json', {'gpu_uuid': uuid, 'initial_compute_processes': sorted(allowed)})
        yield uuid


class LocalClient(WorkerEnvironment):
    def __init__(self, backend, state, directory):
        super().__init__(python=backend.python, log_dir=directory, timeout=backend.settings['load_timeout'])
        self.backend, self.state = backend, state

    def _start(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.errors = open(self.log_dir / 'model.stderr.log', 'a', encoding='utf-8')
        self.responses = queue.Queue()
        self.process = subprocess.Popen([self.python, '-B', '-c',
            'from librsi.alfworld.learning_backend import prepared_worker; prepared_worker()'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
            text=True, encoding='utf-8', cwd=ROOT, start_new_session=os.name != 'nt',
            env=child_environment(self.backend.gpu, self.backend.model, self.backend.base))
        process = self.process
        def receive():
            try:
                for line in process.stdout:
                    self.responses.put(line)
            finally:
                self.responses.put(None)
        threading.Thread(target=receive, daemon=True).start()
        try:
            ready = self.responses.get(timeout=self.timeout)
            if ready is None or json.loads(ready) != {'prepared': True}:
                raise RuntimeError('Model worker preparation failed; inspect model.stderr.log')
        except queue.Empty as exc:
            raise RuntimeError('Model worker preparation timed out') from exc

    def prepare(self):
        self._start()

    def load(self):
        from modeling.initialization import resolve
        result = self._request({'op': 'load', 'model': self.state['model'], 'base': self.backend.base,
            'base_name': self.backend.model, 'initialization': resolve(self.state, {'initialization': 'latest_accepted'}),
            'min_free_mb': self.backend.settings['gpu_min_free_mb'],
            'reserve_mb': self.backend.settings['gpu_reserve_mb']})
        if result.get('model') != self.state['model']:
            raise ValueError('Loaded model identity mismatch')

    def __call__(self, messages, *, seed, temperature, directory, timeout, max_output_tokens=None):
        self.timeout = timeout
        output_budget = self.backend.settings['max_new_tokens'] if max_output_tokens is None else max_output_tokens
        if type(output_budget) is not int or not 0 < output_budget < self.backend.settings['max_length']:
            raise ValueError('Local completion output budget must be positive and below maximum context length')
        payload = {'op': 'complete', 'model': self.state['model'], 'messages': messages,
                   'seed': seed, 'temperature': temperature,
                   'max_new_tokens': output_budget,
                   'max_length': self.backend.settings['max_length']}
        write(Path(directory) / 'request.json', payload)
        result = self._request(payload)
        write(Path(directory) / 'response.json', result)
        if result['model'] != self.state['model']:
            raise ValueError('Completion model identity mismatch')
        return result['message'], result['usage'], digest(payload)


class Backend:
    domain = 'alfworld'

    def __init__(self, *, base, model, gpu, python, settings, output):
        self.base, self.model, self.gpu = str(Path(base).resolve()), model, gpu
        self.python, self.settings, self.output = python, settings, Path(output)
        self.active = None
        self.identity = None
        self.loads = 0
        self.inference_lease = contextlib.ExitStack()

    def client(self, state):
        from modeling.initialization import adapter_identity
        identity = digest([state['model'], adapter_identity(state['adapter_path']) if state.get('adapter_path') else None])
        if identity != self.identity:
            self.close()
            for attempt in range(3):
                try:
                    self.active = LocalClient(self, state, self.output / 'model-workers' / str(self.loads))
                    self.loads += 1
                    self.active.prepare()
                    self.inference_lease.enter_context(gpu_window(self.gpu))
                    self.active.load()
                    break
                except BaseException as exc:
                    # Loading has not dispatched a completion or changed the task ledger.
                    # Reap the failed worker and return the GPU lease to the keeper first.
                    self.close()
                    transient = isinstance(exc, RuntimeError) and (
                        'OutOfMemoryError: CUDA out of memory' in str(exc) or
                        'GPU handoff has missing keeper or unowned compute processes' in str(exc))
                    if not transient or attempt == 2:
                        raise
                    write(self.output / f'load-retry-{self.loads}-{attempt}.json',
                          {'stage': 'before_generation', 'error': str(exc), 'retry': attempt + 1})
                    time.sleep(5)
            self.identity = identity
        return self.active

    def close(self):
        try:
            if self.active:
                self.active.close()
        finally:
            self.active = self.identity = None
            self.inference_lease.close()

    def train(self, state, pool, directory, *, role, recipe, contract, seed):
        from modeling.initialization import resolve, adapter_identity
        self.close()  # Free our own inference process before training; no shared service is touched.
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        initialization = resolve(state, {'initialization': 'latest_accepted'})
        write(directory / 'effective-contract.json', contract)
        command = [self.python, '-B', str(ROOT / 'decico_rsi/modeling/train.py'),
            '--base', self.base, '--pool', str(pool), '--output', str(directory),
            '--effective-data-contract', str(directory / 'effective-contract.json'),
            '--initialization-json', json.dumps(initialization), '--lr', str(recipe['learning_rate']),
            '--batch', str(recipe['effective_batch_size']), '--epochs', str(recipe['epochs']),
            '--failure-weight', str(recipe['failure_weight']), '--data-mixture', 'failure_weighted',
            '--failure-priorities', ','.join(contract['failure_priorities']), '--source-weights', json.dumps({self.domain: 1.0}),
            '--max-length', str(self.settings['max_length']), '--seed', str(seed),
            '--gpu-min-free-mb', str(self.settings['gpu_min_free_mb']),
            '--gpu-training-reserve-mb', str(self.settings['gpu_reserve_mb']), '--gpu-wait-minutes', '30']
        if 'checkpoint_keep' in self.settings:
            command.extend(['--checkpoint-keep', str(self.settings['checkpoint_keep'])])
        write(directory / 'invocation.json', {'argv': command, 'gpu': self.gpu, 'role': role,
              'pool_sha256': sha256(pool), 'initialization': initialization})
        env = child_environment(self.gpu, self.model, self.base)
        env['LIBRSI_ALFWORLD_TRAIN_GPU'] = self.gpu
        with open(directory / 'training.log', 'w', encoding='utf-8') as log:
            try:
                subprocess.run(command, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    env=env, timeout=self.settings['training_timeout'])
            except subprocess.CalledProcessError as exc:
                rejection = directory / 'health-rejection.json'
                if rejection.is_file():
                    from controller.assistance_protocol import TrainingHealthRejected
                    health = read(rejection)
                    if health.get('scope') == 'observed_training_health' and health.get('complete_training') is False:
                        raise TrainingHealthRejected(recipe, health) from exc
                raise
        info = read(directory / 'result.json')
        adapter = str((directory / 'adapter').resolve())
        hashes = adapter_identity(adapter)
        if (any(info['adapter']['sha256'].get(k) != v for k, v in hashes.items()) or not info['health']['adapter_moved'] or
                info['recipe']['actual_optimizer_steps'] < 1 or info['initialization'] != initialization):
            raise ValueError('Training did not return a verified, updated adapter')
        name = self.domain + '-' + role + '-' + digest([str(directory), hashes])[:16]
        candidate = {**state, 'model': name, 'adapter_path': adapter, 'recipe': recipe}
        return candidate, info
