"""Official offline WebAgentTextEnv adapter and isolated JSON-lines client."""
from contextlib import contextmanager
import importlib
from importlib.metadata import distributions, version
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

from librsi.alfworld.env import WorkerEnvironment as TextWorkerEnvironment
from . import SOURCE_COMMIT
from .io import contained, digest
from .tasks import (ATTRIBUTES, HUMAN_GOALS, PRODUCTS,
                    _inspect_checkout, verify_game, verify_source)

RUNTIME_PACKAGES = ('beautifulsoup4', 'cleantext', 'Flask', 'gym', 'numpy',
                    'pyserini', 'rank-bm25', 'requests', 'rich', 'selenium',
                    'spacy', 'en-core-web-sm', 'thefuzz', 'torch', 'tqdm')


def runtime_versions():
    java = subprocess.run(['java', '-version'], capture_output=True, text=True, check=True)
    return {'webshop_commit': SOURCE_COMMIT, 'python': '.'.join(map(str, sys.version_info[:3])),
            'java': (java.stderr or java.stdout).strip(),
            **{name: version(name) for name in RUNTIME_PACKAGES},
            'installed_packages': dict(sorted((dist.metadata['Name'].lower(), dist.version)
                                              for dist in distributions() if dist.metadata['Name']))}


def _official_environment(data_root, seed):
    """Bind official configured paths before importing the official engine.

    Upstream's README asks users to edit utils.py to select the full catalog.
    Assigning those configuration constants before the engine import keeps the
    checkout pristine while using exactly those official full-catalog paths.
    """
    root = Path(data_root).resolve()
    for name, module in tuple(sys.modules.items()):
        if name == 'web_agent_site' or name.startswith('web_agent_site.'):
            file = getattr(module, '__file__', None)
            if not file or not Path(file).resolve().is_relative_to(root):
                raise RuntimeError('A different WebShop checkout is already imported; use an isolated worker')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    utils = importlib.import_module('web_agent_site.utils')
    utils.DEFAULT_FILE_PATH = str(contained(root, PRODUCTS))
    utils.DEFAULT_ATTR_PATH = str(contained(root, ATTRIBUTES))
    utils.HUMAN_ATTR_PATH = str(contained(root, HUMAN_GOALS))
    engine = importlib.import_module('web_agent_site.engine.engine')
    # A preceding direct environment may already have imported the module.
    for name in ('DEFAULT_FILE_PATH', 'DEFAULT_ATTR_PATH', 'HUMAN_ATTR_PATH'):
        setattr(engine, name, getattr(utils, name))
    cls = importlib.import_module('web_agent_site.envs.web_agent_text_env').WebAgentTextEnv
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    return cls(observation_mode='text_rich', file_path=utils.DEFAULT_FILE_PATH,
               num_products=None, human_goals=True, filter_goals=None, limit_goals=-1,
               get_image=False, show_attrs=False, num_prev_obs=0, num_prev_actions=0)


class NativeEnvironment:
    """Runs native search/click and native reward; never calls an expert policy."""
    def __init__(self):
        self.env = None
        self.binding = None
        self.source = None
        self.steps = 0
        self.done = False
        self.rng_state = None

    @contextmanager
    def _random_scope(self):
        external = random.getstate()
        if self.rng_state is not None:
            random.setstate(self.rng_state)
        try:
            yield
        finally:
            self.rng_state = random.getstate()
            random.setstate(external)

    def prepare(self, *, data_root, seed=233):
        _inspect_checkout(Path(data_root).resolve())
        self.close()
        with self._random_scope():
            self.env = _official_environment(data_root, seed)
        return {'goals': self.env.server.goals,
                'product_prices_sha256': digest(self.env.server.product_prices),
                'versions': runtime_versions()}

    def reset(self, *, task, data_root, seed=42, max_steps=50):
        if type(max_steps) is not int or max_steps < 1 or type(seed) is not int:
            raise ValueError('WebShop max_steps must be positive and seed must be an integer')
        binding = (str(Path(data_root).resolve()), task['source_manifest_sha256'])
        verify_game(task, data_root)
        if binding != self.binding:
            self.close()
            _inspect_checkout(Path(data_root).resolve())
            self.source = verify_source(data_root, manifest_path=task['source_manifest_path'],
                expected_sha256=task['source_manifest_sha256'], verify_files=False)
            if runtime_versions() != self.source['runtime_versions']:
                raise RuntimeError('WebShop runtime versions differ from the prepared source')
            with self._random_scope():
                self.env = _official_environment(data_root, self.source['construction_seed'])
            if (digest(self.env.server.goals) != self.source['goals_sha256']
                    or digest(self.env.server.product_prices) != self.source['product_prices_sha256']):
                self.close()
                raise ValueError('Native WebShop goals/prices disagree with frozen source')
            self.binding = binding
        self.steps, self.max_steps, self.done = 0, max_steps, False
        self.rng_state = random.Random(seed).getstate()
        # Reusing the server avoids loading the full catalog for every episode.
        # Drop all sessions to reset visitation and prevent cross-task state.
        self.env.server.user_sessions.clear()
        with self._random_scope():
            observation, _ = self.env.reset(session=task['goal_index'])
        result = self._state(observation, 0.0, False)
        result['versions'] = self.source['runtime_versions']
        return result

    def _page_observation(self, done):
        from bs4 import BeautifulSoup
        page = BeautifulSoup(self.env.browser.page_source, 'html.parser')
        # Only public DOM selectors; never inspect hidden server goals.
        for node in page.select('#instruction-text'):
            node.decompose()
        if done:
            for node in page.select('#stats'):
                node.decompose()
        return self.env.convert_html_to_text(str(page), simple=False)

    def _state(self, observation, reward, native_done):
        reward = float(reward)
        if not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError('Official WebShop reward must be finite and within [0, 1]')
        actions = self.env.get_available_actions() if not native_done else {'clickables': [], 'has_search_bar': False}
        truncated = self.steps >= self.max_steps and not native_done
        self.done = bool(native_done or truncated)
        return {'observation': observation, 'page_observation': self._page_observation(bool(native_done)),
                'reward': reward, 'success': bool(native_done and reward == 1.0), 'done': self.done,
                'terminated': bool(native_done), 'truncated': truncated,
                'available_actions': [f'click[{text}]' for text in actions['clickables'] if text != 'search'],
                'has_search_bar': bool(actions['has_search_bar'])}

    def step(self, action):
        if self.env is None or self.binding is None:
            raise RuntimeError('Reset WebShop before stepping')
        if self.done:
            raise RuntimeError('WebShop episode already ended')
        if not isinstance(action, str):
            raise ValueError('WebShop action must be text')
        # Upstream invalid actions are silent no-ops. Report that public-DOM
        # acceptance boundary to data admission without changing native behavior.
        match = re.match(r'(.+)\[(.+)\]', action)
        action_valid = False
        if match:
            name, argument = match.groups()
            argument = argument.lower()
            action_valid = name == 'search' or (name == 'click' and argument != 'search'
                and argument in self.env.get_available_actions()['clickables'])
        with self._random_scope():
            observation, reward, done, _ = self.env.step(action)
        self.steps += 1
        state = self._state(observation, reward, bool(done))
        state['action_valid'] = action_valid
        return state

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
        self.binding = self.source = None
        self.rng_state = None


class WorkerEnvironment(TextWorkerEnvironment):
    """Same RPC/lifecycle contract as ALFWorld, using the WebShop native worker."""
    def __init__(self, *, python=None, log_dir, timeout=60, startup_timeout=1800):
        if timeout <= 0 or startup_timeout <= 0:
            raise ValueError('WebShop worker timeouts must be positive')
        super().__init__(python=python, log_dir=log_dir, timeout=timeout)
        self.startup_timeout = startup_timeout
        self._native_binding = None

    def reset(self, **kwargs):
        # A full catalog/index load is setup work. Give only that cold reset a
        # larger RPC budget; ordinary actions and warm resets stay bounded.
        binding = (str(Path(kwargs['data_root']).resolve()),
                   kwargs['task']['source_manifest_sha256'])
        cold = self.process is None or self._native_binding != binding
        ordinary_timeout = self.timeout
        if cold:
            self.timeout = self.startup_timeout
        try:
            result = super().reset(**kwargs)
        except Exception:
            self._native_binding = None
            raise  # Never retry a failed setup or action automatically.
        else:
            self._native_binding = binding
            return result
        finally:
            self.timeout = ordinary_timeout

    def _start(self):
        import queue
        import threading
        self.responses = queue.Queue()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['PYTHONUNBUFFERED'] = '1'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        root = Path(__file__).resolve().parents[2]
        env['PYTHONPATH'] = str(root) + os.pathsep + env.get('PYTHONPATH', '')
        self.errors = open(self.log_dir / 'environment.stderr.log', 'a', encoding='utf-8')
        self.process = subprocess.Popen([self.python, '-B', '-m', 'librsi.webshop.worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
            text=True, encoding='utf-8', env=env, cwd=root, start_new_session=os.name != 'nt')
        process = self.process
        responses = self.responses
        def receive():
            try:
                for line in process.stdout:
                    responses.put(line)
            finally:
                responses.put(None)
        threading.Thread(target=receive, daemon=True).start()

    def prepare(self, *, data_root, seed=233):
        return self._request({'op': 'prepare', 'data_root': str(data_root), 'seed': seed})
