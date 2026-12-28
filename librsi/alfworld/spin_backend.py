"""Method-owned HTTP Student inference and a dedicated SPIN training GPU."""
import copy
import os
from pathlib import Path
import subprocess
import time

from .campaign import ROOT
from .dynmeanbo_backend import RemoteBackend, Services as NativeServices
from .evaluation import OpenAICompletion
from .io import digest, read, write
from .learning_backend import child_environment
from . import spin_samples


class Backend(RemoteBackend):
    demonstration_api = spin_samples
    def train_spin(self, opponent, pairs, validation, params, directory, *, seed, contract):
        from librsi.operators.spin import verify_opponent
        from modeling.device import memory_requirement
        from librsi.deployment import shared_lease_fds
        from controller.resource_locks import inherited_fds
        self.close()
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        request = {'data_domain': self.domain, 'base': self.base, 'base_name': self.model,
            'opponent': verify_opponent(opponent), 'pairs': pairs, 'validation': validation,
            'params': params, 'seed': seed, self.domain + '_demonstrations': contract,
            'required_free_mib': memory_requirement(self.base, self.settings['gpu_min_free_mb'], self.settings['gpu_reserve_mb']),
            'gpu_wait_minutes': 30}
        self.demonstration_api.validate_request(request)
        path = directory / 'request.json'
        write(path, request)
        command = [self.python, '-B', '-m', 'modeling.spin_train', '--request', str(path)]
        env = child_environment(self.gpu, self.model, self.base)
        env['PYTHONPATH'] = str(ROOT / 'decico_rsi') + os.pathsep + str(ROOT)
        env['LIBRSI_ALFWORLD_TRAIN_GPU'] = self.training_uuid
        env['DECICO_RSI_STUDENT_ONLY'] = '1'
        write(directory / 'invocation.json', {'argv': command, 'gpu': self.gpu,
            'gpu_uuid': self.training_uuid, 'request_sha256': digest(request)})
        with (directory / 'training.log').open('w', encoding='utf-8') as log:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                check=True, timeout=self.settings['training_timeout'],
                pass_fds=tuple(sorted(set(inherited_fds()) | set(shared_lease_fds()))))
        result = read(directory / 'result.json')
        if result.get('request_sha256') != digest(request) or result.get('health', {}).get('finite') is not True:
            raise ValueError('SPIN trainer did not return a matching finite update')
        return result


class Services(NativeServices):
    demonstration_api = spin_samples
    @staticmethod
    def initial_harness():
        from .harness import initial
        return initial()
    def __init__(self, *, demonstration_contract, **kwargs):
        super().__init__(**kwargs)
        self.demonstration_contract = copy.deepcopy(demonstration_contract)
        self.pool_sha256 = demonstration_contract['pool_sha256']
        self.costs['spin_generation_calls'] = 0

    def demonstrations(self):
        return self.demonstration_api.demonstrations(self.demonstration_contract['pool'], self.rows,
                                           expected_sha256=self.pool_sha256)

    def read_harness(self, state):
        from .harness import initial
        previous = self.model
        self.model = state['model']
        try:
            artifact = super().read_harness(state)
        finally:
            self.model = previous
        if artifact != self.initial_harness():
            raise ValueError('SPIN cannot replace its fixed demonstration Harness')
        return artifact

    def spin_generate(self, messages, opponent, directory, *, temperature, seed):
        self.backend.client(opponent)  # Own receipt and adapter admission before generation.
        client = OpenAICompletion(self.backend.api_base, opponent['model'],
            self.config['execution']['request_timeout'], max_output_tokens=self.config['backend']['max_new_tokens'])
        self.costs['model_calls'] += 1
        self.costs['spin_generation_calls'] += 1
        self.flush()
        try:
            message, usage, request_sha = client(messages, seed=seed, temperature=temperature,
                top_p=1.0, top_k=-1, directory=directory, timeout=self.config['execution']['request_timeout'])
            for field, key in (('prompt_tokens', 'input_tokens'), ('completion_tokens', 'output_tokens')):
                value = usage.get(field)
                if type(value) is int and value >= 0:
                    self.costs[key] += value
                else:
                    self.costs['usage_complete'] = False
            write(Path(directory) / 'raw-completion.json', {'message': message, 'usage': usage,
                'request_sha256': request_sha, 'opponent': opponent})
        except Exception:
            self.costs['usage_complete'] = False
            raise
        finally:
            self.flush()
            client.close()
        if usage.get('finish_reason') not in ('stop', 'length', 'tool_calls'):
            raise RuntimeError('SPIN raw response did not complete; no automatic retry')
        message = copy.deepcopy(message)
        if message.get('content') is None:
            message['content'] = ''
        if usage['finish_reason'] == 'length':
            message['_rsi_raw_prefix'] = True  # Do not fabricate an EOS for a capped sample.
        return message

    def spin_train(self, opponent, pairs, validation, params, directory, *, seed):
        contract = self.demonstration_contract
        self.demonstration_api.validate_request({self.domain + '_demonstrations': contract, 'params': params,
                                       'pairs': pairs, 'validation': validation})
        self.costs['training_runs'] += 1
        self.flush()
        start = time.monotonic()
        try:
            return self.backend.train_spin(opponent, pairs, validation, params, directory, seed=seed, contract=contract)
        finally:
            self.costs['training_seconds'] += time.monotonic() - start
            self.flush()
