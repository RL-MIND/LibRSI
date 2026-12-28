"""CPU-only ALFWorld backend and an isolated JSON-lines worker client."""
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading

from .tasks import verify_game

PINNED = {'alfworld': '0.4.2', 'textworld': '1.7.0'}


class NativeEnvironment:
    """Uses the official engine and demangler, never an expert wrapper."""
    def __init__(self):
        self.env = None

    def reset(self, *, task, data_root, seed, max_steps):
        from importlib.metadata import version
        versions = {name: version(name) for name in PINNED}
        if versions != PINNED:
            raise RuntimeError('Install requirements-alfworld.txt; found ' + str(versions))
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
        self.close()
        game = verify_game(task, data_root)
        infos = textworld.EnvInfos(won=True, admissible_commands=True)
        env_id = textworld.gym.register_games(
            [str(game)], infos, batch_size=1, asynchronous=False,
            max_episode_steps=max_steps, wrappers=[AlfredDemangler(shuffle=False)])
        self.env = textworld.gym.make(env_id)
        self.env.seed(seed)
        obs, info = self.env.reset()
        return {'observation': obs[0], 'success': bool(info.get('won', [False])[0]),
                'done': False, 'available_actions': list(info.get('admissible_commands', [[]])[0]),
                'versions': versions}

    def step(self, action):
        obs, _, done, info = self.env.step([action])
        return {'observation': obs[0], 'success': bool(info['won'][0]),
                'done': bool(done[0]),
                'available_actions': list(info.get('admissible_commands', [[]])[0])}

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class WorkerEnvironment:
    def __init__(self, *, python=None, log_dir, timeout=60):
        self.python = python or sys.executable
        self.log_dir = Path(log_dir)
        self.timeout = timeout
        self.process = None
        self.errors = None
        self.responses = queue.Queue()

    def _start(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['ALFWORLD_DATA'] = str((self.log_dir / 'cache').resolve())
        env['PYTHONUNBUFFERED'] = '1'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        root = Path(__file__).resolve().parents[2]
        env['PYTHONPATH'] = str(root) + os.pathsep + env.get('PYTHONPATH', '')
        self.errors = open(self.log_dir / 'environment.stderr.log', 'a', encoding='utf-8')
        self.process = subprocess.Popen(
            [self.python, '-B', '-m', 'librsi.alfworld.worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
            text=True, encoding='utf-8', env=env, cwd=root,
            start_new_session=os.name != 'nt')
        process = self.process
        def receive():
            try:
                for line in process.stdout:
                    self.responses.put(line)
            finally:
                self.responses.put(None)
        threading.Thread(target=receive, daemon=True).start()

    def _request(self, request):
        if self.process is None:
            self._start()
        try:
            self.process.stdin.write(json.dumps(request) + '\n')
            self.process.stdin.flush()
            line = self.responses.get(timeout=self.timeout)
            if line is None:
                raise RuntimeError('Environment worker exited; inspect environment.stderr.log')
            result = json.loads(line)
            if 'error' in result:
                raise RuntimeError('Environment worker: ' + result['error'])
            return result
        except queue.Empty as exc:
            self.close()
            raise RuntimeError('Environment RPC timed out') from exc

    def reset(self, **kwargs):
        return self._request({'op': 'reset', **kwargs, 'data_root': str(kwargs['data_root'])})

    def step(self, action):
        return self._request({'op': 'step', 'action': action})

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                if self.process.poll() is None:
                    if os.name != 'nt':
                        os.killpg(self.process.pid, signal.SIGKILL)
                    else:
                        self.process.kill()
                    self.process.wait(timeout=5)
            finally:
                self.process.stdout.close()
                self.process = None
                self.errors.close()
