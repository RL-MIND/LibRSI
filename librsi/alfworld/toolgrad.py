"""Answer-first ToolGrad on ALFWorld scenes, with isolated native-action branches."""
import copy
import json
from pathlib import Path
import re

from librsi.api import Availability
from librsi.operators.toolgrad import ToolGradData
from librsi.operators.toolgrad_backend import cached
from librsi.operators.toolgrad_core import generate as build_workflow, InvalidGeneration
from .env import WorkerEnvironment
from .evaluation import POLICY, parse_action
from .io import digest, read, sha256, write
from .tasks import verify_game

VERSION = 'toolgrad-alfworld-v1'
COMMANDS = {
    'look': ('look', ()), 'inventory': ('inventory', ()),
    'go_to': ('go to {receptacle}', ('receptacle',)),
    'open': ('open {receptacle}', ('receptacle',)), 'close': ('close {receptacle}', ('receptacle',)),
    'take': ('take {object} from {receptacle}', ('object', 'receptacle')),
    'move': ('move {object} to {receptacle}', ('object', 'receptacle')),
    'clean': ('clean {object} with {receptacle}', ('object', 'receptacle')),
    'heat': ('heat {object} with {receptacle}', ('object', 'receptacle')),
    'cool': ('cool {object} with {receptacle}', ('object', 'receptacle')),
    'use': ('use {object}', ('object',)),
}


def catalog():
    return [{'schema': {'type': 'function', 'function': {'name': name,
             'description': 'Execute one native ALFWorld text command: ' + template,
             'parameters': {'type': 'object', 'properties': {key: {'type': 'string', 'minLength': 1,
                 'maxLength': 150, 'pattern': r'^[^\r\n]+$'} for key in keys},
                 'required': list(keys), 'additionalProperties': False}}}}
            for name, (template, keys) in COMMANDS.items()]


def command(name, arguments):
    if name not in COMMANDS or not isinstance(arguments, dict):
        raise ValueError('Unknown native command')
    template, keys = COMMANDS[name]
    if set(arguments) != set(keys) or any(not isinstance(v, str) or not v.strip() or
            len(v) > 150 or '\n' in v or '\r' in v for v in arguments.values()):
        raise ValueError('Invalid native-command arguments')
    return parse_action({'content': template.format(**arguments)})


def observation(text, *, initial=False):
    # Native ALFWorld resets have one goal line. Fail closed if its format changes.
    pattern = r'(?im)^\s*(?:your task is to|task)\s*:[^\r\n]*(?:\r?\n|$)'
    value, removed = re.subn(pattern, '', text)
    if initial and removed != 1:
        raise ValueError('Cannot safely separate original ALFWorld goal from initial observation')
    return value.strip()


def output_for(state):
    text = observation(state['observation'])
    invalid = not text or text.lower().startswith(('nothing happens', "you can't", 'you cannot', 'invalid action'))
    return {'observation': text, **({'error': 'native_command_rejected'} if invalid else {})}


def ordered_steps(workflow):
    return sorted([s for chain in workflow['chains'].values() for s in chain], key=lambda s: s['sequence'])


class SceneBackend:
    version = VERSION
    completion_options = {}
    command = staticmethod(command)
    output_for = staticmethod(output_for)
    instruction = ('\nThese APIs execute native household text commands. Use numbered names seen in '
                   'observations. Build a useful executable household workflow; the original benchmark '
                   'goal is not provided. No hidden state, walkthrough or legal-action oracle is available.')

    @staticmethod
    def initial_observation(state):
        return observation(state['observation'], initial=True)

    def __init__(self, services, row, directory, *, steps, temperature):
        if services.allowed.get(row['task_id']) != digest(row) or row.get('split_role') != 'improve':
            raise ValueError('ToolGrad requires an unchanged Improve scene')
        self.services, self.row, self.directory = services, row, Path(directory)
        self.steps, self.temperature, self.prefix = steps, temperature, []
        self.generator = {'model': services.config['student']['name'], 'adapter_path': None}
        env = self.environment(self.directory / 'initial')
        try:
            self.initial = env.reset(task=row, data_root=services.data_root,
                                     seed=services.env_seed, max_steps=steps)
            self.scene = self.initial_observation(self.initial)
        finally:
            env.close()

    def environment(self, log_dir):
        return WorkerEnvironment(python=self.services.env_python, log_dir=log_dir)

    def begin_step(self, workflow):
        self.prefix = copy.deepcopy(ordered_steps(workflow))

    def complete(self, stage, instruction, payload, directory, seed):
        if stage == 'propose' and self.prefix:
            last = read(Path(self.prefix[-1]['receipt']).with_name('private-state.json'))
            if last['after']['done'] or last['after']['success']:
                return {'proposals': []}  # Never extend a terminated branch.
        if stage in ('propose', 'execute'):
            payload = {**payload, 'initial_observation': self.scene,
                       'committed_prefix': [{'command': self.command(s['name'], s['arguments']),
                                             'output': s['output']} for s in self.prefix]}
        instruction += self.instruction
        request = {'stage': stage, 'instruction': instruction, 'payload': payload, 'seed': seed,
                   'model': self.generator['model'], 'temperature': self.temperature}
        if self.completion_options:
            request['completion_options'] = dict(self.completion_options)
        def invoke():
            services = self.services
            if services.round_proposals >= services.config['max_proposal_calls']:
                raise RuntimeError('ToolGrad generator-call budget exhausted; no promotion')
            services.round_proposals += 1
            for key in ('model_calls', 'proposal_calls', 'toolgrad_generator_calls'):
                services.costs[key] = services.costs.get(key, 0) + 1
            services.flush()
            client = services.backend.client(self.generator)
            try:
                message, usage, identity = client([{'role': 'system', 'content': instruction},
                    {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}], seed=seed,
                    temperature=self.temperature, directory=Path(directory) / 'call',
                    timeout=services.config['execution']['request_timeout'], **self.completion_options)
            except Exception:
                services.costs['usage_complete'] = False
                services.flush()
                raise
            for field, key in (('prompt_tokens', 'input_tokens'), ('completion_tokens', 'output_tokens')):
                value = usage.get(field)
                if type(value) is int and value >= 0:
                    services.costs[key] += value
                else:
                    services.costs['usage_complete'] = False
            services.flush()
            return {'message': message, 'usage': usage, 'request_sha256': identity}
        result = cached(directory, request, invoke)
        if result['usage'].get('finish_reason') != 'stop' or result['message'].get('tool_calls'):
            raise InvalidGeneration('Incomplete or non-text ToolGrad generation')
        try:
            value = json.loads(result['message'].get('content') or '')
        except (ValueError, TypeError) as exc:
            raise InvalidGeneration('ToolGrad must return JSON') from exc
        if not isinstance(value, dict):
            raise InvalidGeneration('ToolGrad must return a JSON object')
        return value

    def step(self, env, action):
        self.services.costs['environment_steps'] += 1
        self.services.costs['toolgrad_environment_steps'] = self.services.costs.get('toolgrad_environment_steps', 0) + 1
        self.services.flush()
        return env.step(action)

    def execute(self, tool, arguments, directory):
        name = tool['schema']['function']['name']
        action = self.command(name, arguments)
        request = {'version': self.version, 'row_sha256': digest(self.row), 'env_seed': self.services.env_seed,
                   'max_steps': self.steps, 'prefix': [self.command(s['name'], s['arguments']) for s in self.prefix],
                   'command': action}
        def invoke():
            env = self.environment(Path(directory) / 'environment')
            try:
                state = env.reset(task=self.row, data_root=self.services.data_root,
                                  seed=self.services.env_seed, max_steps=self.steps)
                if state != self.initial:
                    raise ValueError('ToolGrad initial environment changed')
                for step in self.prefix:
                    if state['done'] or state['success']:
                        raise ValueError('Committed prefix continues beyond termination')
                    state = self.step(env, self.command(step['name'], step['arguments']))
                    expected = read(Path(step['receipt']).with_name('private-state.json'))['after']
                    if state != expected or self.output_for(state) != step['output']:
                        raise ValueError('ToolGrad committed prefix replay mismatch')
                if state['done'] or state['success']:
                    return {'error': 'environment_already_terminated'}
                state = self.step(env, action)
                write(Path(directory) / 'private-state.json', {'after': state})
                return self.output_for(state)
            finally:
                env.close()
        return cached(directory, request, invoke)

    def certify(self, bundle_path):
        bundle = read(bundle_path)
        steps = ordered_steps(bundle['generated']['workflow'])
        env = self.environment(Path(bundle_path).parent / 'admission-replay')
        try:
            state = env.reset(task=self.row, data_root=self.services.data_root,
                              seed=self.services.env_seed, max_steps=self.steps)
            if state != self.initial:
                raise ValueError('ToolGrad admission initial state changed')
            for step in steps:
                if state['done'] or state['success']:
                    raise ValueError('Selected workflow extends past environment termination')
                state = self.step(env, self.command(step['name'], step['arguments']))
                if state != read(Path(step['receipt']).with_name('private-state.json'))['after']:
                    raise ValueError('Selected workflow fails independent replay')
            files = {}
            for step in steps:
                root = Path(step['receipt']).parent
                for name in ('request.json', 'result.json', 'private-state.json'):
                    files[str((root / name).resolve())] = sha256(root / name)
            write(Path(bundle_path).with_name('replay.json'), {'version': self.version, 'valid': True,
                'bundle_sha256': sha256(bundle_path), 'steps': len(steps), 'files': files,
                'benchmark_score_claim': False})
        finally:
            env.close()


def samples(bundle_path):
    bundle_path = Path(bundle_path).resolve()
    b = read(bundle_path)
    if b.get('format') != VERSION or b['row'].get('domain') != 'alfworld' or b['row'].get('split_role') != 'improve':
        raise ValueError('ToolGrad supervision requires an ALFWorld Improve scene')
    verify_game(b['row'], b['data_root'])
    proof_path = bundle_path.with_name('replay.json')
    proof = read(proof_path)
    if (proof.get('version') != VERSION or proof.get('valid') is not True or
            proof.get('benchmark_score_claim') is not False or proof['bundle_sha256'] != sha256(bundle_path)):
        raise ValueError('Missing or changed ToolGrad replay proof')
    workflow = b['generated']['workflow']
    selected, current = [], {'chains': {}, 'query': '', 'response': ''}
    for event in b['generated']['trace']:
        if event['before'] != current:
            raise ValueError('Discontinuous ToolGrad workflow')
        if event['after'] != current:
            choice = event['selection']
            reports = [r for r in event['reports'] if r['id'] == choice['id'] and r['success'] is True]
            if len(reports) != 1:
                raise ValueError('ToolGrad selected an unsuccessful branch')
            selected.append(reports[0]['step'])
            if ordered_steps(event['after']) != selected:
                raise ValueError('ToolGrad changed unselected workflow content')
        current = event['after']
    if current != workflow or ordered_steps(workflow) != selected or proof['steps'] != len(selected):
        raise ValueError('ToolGrad final workflow differs from selected branches')
    evidence_files = {}
    for step in selected:
        root = Path(step['receipt']).parent
        evidence_files.update({str((root / name).resolve()): sha256(root / name)
                               for name in ('request.json', 'result.json', 'private-state.json')})
    if evidence_files != proof['files']:
        raise ValueError('ToolGrad execution evidence changed')
    if not selected:
        return []
    messages = [{'role': 'system', 'content': POLICY}, {'role': 'user', 'content':
        observation(b['initial']['observation'], initial=True) + '\n\nYour task is to: ' + workflow['query']}]
    result, prefix = [], []
    for index, step in enumerate(selected):
        action = command(step['name'], step['arguments'])
        receipt = read(step['receipt'])
        request = read(Path(step['receipt']).with_name('request.json'))
        expected = {'version': VERSION, 'row_sha256': digest(b['row']), 'env_seed': b['env_seed'],
                    'max_steps': b['max_steps'], 'prefix': prefix, 'command': action}
        state = read(Path(step['receipt']).with_name('private-state.json'))['after']
        if (step.get('success') is not True or 'error' in receipt or receipt != step['output'] or
                receipt != output_for(state) or request['request'] != expected or
                request['result_sha256'] != digest(receipt)):
            raise ValueError('ToolGrad step differs from native execution receipt')
        target = {'role': 'assistant', 'content': action}
        sample = {'origin': 'alfworld_toolgrad', 'task': {'domain': 'alfworld',
            'task_id': 'toolgrad-' + digest([b['row']['task_id'], workflow['query'],
                                           [command(s['name'], s['arguments']) for s in selected]])},
            'category': b['row']['category'], 'split_role': 'improve', 'split_group': b['row']['split_group'],
            'messages': copy.deepcopy(messages), 'target': target, 'tools': None, 'failure_labels': [],
            'verification': {'alignment_version': VERSION, 'role': 'student', 'resolved': True,
                'benchmark_score_claim': False, 'bundle': str(bundle_path), 'bundle_sha256': sha256(bundle_path),
                'replay_sha256': sha256(proof_path), 'step_index': index}}
        sample['sample_id'] = digest([VERSION, sample['split_group'], sample['messages'], target])
        result.append(sample)
        prefix.append(action)
        messages += [target, {'role': 'user', 'content': receipt['observation']}]
    return result


def validate_sample(sample, allowed=None):
    proof = sample['verification']
    if proof.get('alignment_version') != VERSION or proof.get('role') != 'student' or proof.get('benchmark_score_claim') is not False:
        raise ValueError('ToolGrad samples are synthetic Student supervision, not benchmark successes')
    bundle_path = Path(proof['bundle'])
    if sha256(bundle_path) != proof['bundle_sha256'] or sha256(bundle_path.with_name('replay.json')) != proof['replay_sha256']:
        raise ValueError('ToolGrad provenance changed')
    b = read(bundle_path)
    if allowed is not None and allowed.get(('alfworld', str(b['row']['task_id']))) != b['row']:
        raise ValueError('ToolGrad source is outside immutable Improve partition')
    if sample not in samples(bundle_path):
        raise ValueError('ToolGrad sample differs from verified native workflow')
    return True


def generate(services, directory, *, settings, seed, **unused):
    from .learning import ALFWorldReReST
    # Reuse category balancing and ensure both train/validation source groups are represented.
    picker = ALFWorldReReST(max_tasks=max(2, settings['workflows']))
    context = copy.copy(services.context)
    context.seed = seed
    rows = context.config.get('_operator_v1_workflow_rows') or picker._rows(context)
    records = []
    stats = {'backend': VERSION, 'requested_workflows': settings['workflows'], 'compiled_workflows': 0,
             'selected_actions': 0,
             'generator_model': services.config['student']['name'], 'generator_initialization': 'frozen_base',
             'benchmark_score_claim': False}
    for index in range(settings['workflows']):
        row = rows[index % len(rows)]
        where = Path(directory) / 'workflows' / str(index)
        backend = SceneBackend(services, row, where, steps=settings['steps'], temperature=settings['temperature'])
        generated = build_workflow(catalog(), backend, where, seed=seed + index,
            **{k: settings[k] for k in ('steps', 'batch_size', 'num_proposals', 'max_attempts', 'workers')})
        path = where / 'bundle.json'
        write(path, {'format': VERSION, 'row': row, 'data_root': str(Path(services.data_root).resolve()),
                     'env_seed': services.env_seed, 'max_steps': settings['steps'], 'initial': backend.initial,
                     'generated': generated})
        backend.certify(path)
        compiled = samples(path)
        records.extend(compiled)
        stats['compiled_workflows'] += bool(compiled)
        stats['selected_actions'] += len(compiled)
        write(Path(directory) / 'progress.json', {**stats, 'completed_workflows': index + 1})
    stats['generated_samples'] = len(records)
    write(Path(directory) / 'summary.json', stats)
    return records, stats


class ALFWorldToolGrad(ToolGradData):
    def __init__(self, workflows=12, steps=4, batch_size=11, num_proposals=2,
                 max_attempts=2, workers=1, temperature=0.7, training=None):
        if workers != 1:
            raise ValueError('Local ALFWorld generator requires workers=1 (serial model RPC)')
        if workflows < 2:
            raise ValueError('At least two workflows are required for grouped training/validation')
        super().__init__(backend='bfcl', workflows=workflows, steps=steps, batch_size=batch_size,
            num_proposals=num_proposals, max_attempts=max_attempts, workers=workers,
            temperature=temperature, training=training, candidate_tools=11, distractors='random')

    @property
    def method_name(self):
        return 'ToolGrad-ALFWorld'

    def available(self, context):
        from common import is_validation_group
        rows = context.improve_rows
        ready = bool(rows) and all(r.get('domain') == 'alfworld' and r.get('split_role') == 'improve' for r in rows)
        ready = ready and {is_validation_group(r['split_group']) for r in rows} == {False, True}
        return Availability(ready, 'ready' if ready else 'need_alfworld_improve_train_and_validation_groups')

    @staticmethod
    def validate_pool(records, rows):
        from .learning_samples import validate_pool
        return validate_pool(records, rows)

    @staticmethod
    def training_config(context, settings, records):
        from .learning import ALFWorldReReST
        return ALFWorldReReST.training_config(context, settings, role='student')

    def generate(self, services, directory, **kwargs):
        return generate(services, directory, **kwargs)
