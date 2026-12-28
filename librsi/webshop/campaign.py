"""WebShop dependencies for the shared single-Selection Harness controller."""
import queue
from functools import partial
import sys
import threading
from pathlib import Path

from librsi.alfworld import campaign as shared
from .evaluation import POLICY, OpenAICompletion, run_episode, summarize, replay
from .env import WorkerEnvironment
from .harness import bootstrap, initial, save, validate
from .tasks import load, subset, verify_game
from .operators import WebShopGEPA, WebShopMetaHarness
from .ace import WebShopACE
from .reasoningbank import WebShopReasoningBank
from .parallel import CompletionPool, validate as validate_parallel, SingleEndpointPool, SerializedPool

DOMAIN = 'webshop'
ROOT = shared.ROOT
METHODS = {'gepa': WebShopGEPA, 'metaharness': WebShopMetaHarness,
           'ace': WebShopACE, 'reasoningbank': WebShopReasoningBank}
paired_gate = shared.paired_gate


class _EnvironmentLease:
    """Return a worker to its campaign without unloading the immutable catalog."""
    def __init__(self, services, environment):
        self.services, self.environment = services, environment
        self.closed = False

    def _active(self):
        if self.closed or self.services._environments_closed:
            raise RuntimeError('WebShop environment lease has been released')
        return self.environment

    def reset(self, **kwargs):
        return self._active().reset(**kwargs)

    def step(self, action):
        return self._active().step(action)

    def close(self):
        with self.services._environment_lock:
            if not self.closed:
                self.closed = True
                if not self.services._environments_closed:
                    self.services._environments.put(self.environment)


class Services(shared.Services):
    domain = DOMAIN
    summary_builder = staticmethod(summarize)
    harness_validator = staticmethod(validate)
    harness_saver = staticmethod(save)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._environments = queue.SimpleQueue()
        self._all_environments = []
        self._environment_lock = threading.Lock()
        self._environments_closed = False
        self._proposal_client = None

    def _evaluate_parallel(self, *args, **kwargs):
        original = self.client
        if not hasattr(original, 'lane'):
            self.client = SerializedPool(original)
        try:
            return super()._evaluate_parallel(*args, **kwargs)
        finally:
            self.client = original

    def reflection_client(self):
        if isinstance(self.client, (CompletionPool, SingleEndpointPool)):
            return self.client
        if not getattr(self, 'api_base', None):
            return partial(self.client, max_output_tokens=8192)
        if self._proposal_client is None:
            self._proposal_client = OpenAICompletion(self.api_base, self.model,
                self.config['execution']['request_timeout'], max_output_tokens=8192)
        return self._proposal_client

    def borrow_environment(self):
        # A native catalog/search server survives resets; parallel episodes each
        # borrow their own worker. No actor can see another session's state.
        with self._environment_lock:
            if self._environments_closed:
                raise RuntimeError('WebShop environment pool is closed')
            try:
                env = self._environments.get_nowait()
            except queue.Empty:
                env = WorkerEnvironment(python=self.env_python,
                    log_dir=self.output / 'environment-workers' / str(len(self._all_environments)))
                self._all_environments.append(env)
        return _EnvironmentLease(self, env)

    def episode_runner(self, *args, **kwargs):
        env = self.borrow_environment()
        try:
            return run_episode(*args, **kwargs, environment=env)
        finally:
            env.close()

    def close_environments(self):
        if self._proposal_client is not None:
            self._proposal_client.close()
            self._proposal_client = None
        with self._environment_lock:
            self._environments_closed = True
            environments = self._all_environments[:]
            self._all_environments.clear()
            while not self._environments.empty():
                self._environments.get_nowait()
        for env in environments:
            env.close()

    def replay_runner(self, episode, data_root, *, env_python=None):
        # Independently reset and replay native actions, reusing only the loaded
        # immutable catalog; no observations or verdicts are borrowed.
        env = self.borrow_environment()
        try:
            return replay(episode, data_root, env_python=env_python, environment=env)
        finally:
            env.close()

    def ace_complete(self, prompt, directory, *, role, backend, seed):
        from .ace import complete
        return complete(self, prompt, directory, role=role, backend=backend, seed=seed)

    @staticmethod
    def ace_token_count(text):
        from .ace import token_count
        return token_count(text)


def prepare(config, partition, data_root):
    prepared = shared.prepare(config, partition, data_root, runtime=sys.modules[__name__])
    parallel = prepared[0].get('parallel_evaluation')
    if parallel and 'api_bases' in parallel and (parallel['action_max_tokens'] != 256 or parallel['proposal_max_tokens'] != 8192):
        raise ValueError('WebShop parallel action/proposal token budgets must remain 256/8192')
    return prepared


def optimize(*args, **kwargs):
    if kwargs.get('baseline_from') is not None:
        raise ValueError('WebShop currently supports fresh campaigns; ALFWorld baseline recovery is not transferable')
    return shared.optimize(*args, **kwargs, runtime=sys.modules[__name__])


def create_completion(config, api_base, model):
    settings = config.get('parallel_evaluation')
    timeout = config['execution']['request_timeout']
    if settings and 'api_bases' not in settings:
        return SingleEndpointPool(api_base, model, timeout)
    return CompletionPool(settings, model, timeout) if settings else OpenAICompletion(api_base, model, timeout)
