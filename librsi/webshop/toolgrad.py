"""Answer-first ToolGrad workflows executed in isolated native WebShop sessions."""
import copy
from pathlib import Path

from librsi.api import Availability
from librsi.operators.toolgrad import ToolGradData
from librsi.operators.toolgrad_core import generate as build_workflow
from librsi.alfworld.toolgrad import SceneBackend as NativeSceneBackend, ordered_steps
from .env import WorkerEnvironment
from .evaluation import POLICY, parse_action
from .io import digest, read, sha256, write
from .tasks import verify_game

VERSION = 'toolgrad-webshop-v1'
COMMANDS = {'search': 'query', 'click': 'target'}


def catalog():
    return [{'schema': {'type': 'function', 'function': {'name': name,
        'description': 'Execute one native WebShop ' + name + ' action on the current browser page.',
        'parameters': {'type': 'object', 'properties': {key: {'type': 'string', 'minLength': 1,
            'maxLength': 400, 'pattern': r'^[^\r\n\[\]]+$'}},
            'required': [key], 'additionalProperties': False}}}}
        for name, key in COMMANDS.items()]


def command(name, arguments):
    if name not in COMMANDS or not isinstance(arguments, dict) or set(arguments) != {COMMANDS[name]}:
        raise ValueError('Unknown or malformed native WebShop command')
    value = arguments[COMMANDS[name]]
    if (not isinstance(value, str) or not value.strip() or len(value) > 400 or
            any(char in value for char in ('\n', '\r', '[', ']'))):
        raise ValueError('Invalid native WebShop command arguments')
    return parse_action({'content': name + '[' + value + ']'})


def page_observation(state):
    # This is rendered by the native worker from visible HTML after removing
    # the original instruction and terminal statistics DOM nodes. Never fall
    # back to observation, which still contains the benchmark instruction.
    text = state.get('page_observation')
    if not isinstance(text, str) or not text.strip():
        raise ValueError('ToolGrad requires a goal-free native browser page')
    return text


def output_for(state):
    text = page_observation(state)
    invalid = state.get('action_valid') is False or text.strip().lower().startswith(
        ('invalid action', 'invalid click', 'invalid search'))
    return {'observation': text, **({'error': 'native_command_rejected'} if invalid else {})}


class SceneBackend(NativeSceneBackend):
    version = VERSION
    completion_options = {'max_output_tokens': 8192}
    command = staticmethod(command)
    output_for = staticmethod(output_for)
    initial_observation = staticmethod(page_observation)
    instruction = ('\nThese APIs execute native WebShop browser actions. Search for products and click '
        'only product identifiers, options or buttons present on the CURRENT page. Build a useful '
        'shopping workflow from actual responses. The original benchmark instruction and reward '
        'are withheld. No hidden product attributes, target item or expert action is available.')

    def environment(self, log_dir):
        if hasattr(self.services, 'borrow_environment'):
            return self.services.borrow_environment()
        return WorkerEnvironment(python=self.services.env_python, log_dir=log_dir)


def samples(bundle_path):
    bundle_path = Path(bundle_path).resolve()
    b = read(bundle_path)
    if b.get('format') != VERSION or b['row'].get('domain') != 'webshop' or b['row'].get('split_role') != 'improve':
        raise ValueError('ToolGrad supervision requires a WebShop Improve scene')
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
        page_observation(b['initial']) + '\n\nInstruction:\n' + workflow['query']}]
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
        sample = {'origin': 'webshop_toolgrad', 'task': {'domain': 'webshop',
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
    if allowed is not None and allowed.get(('webshop', str(b['row']['task_id']))) != b['row']:
        raise ValueError('ToolGrad source is outside immutable Improve partition')
    if sample not in samples(bundle_path):
        raise ValueError('ToolGrad sample differs from verified native workflow')
    return True


def generate(services, directory, *, settings, seed, **unused):
    from .learning import WebShopReReST
    # Reuse category balancing and ensure both train/validation source groups are represented.
    picker = WebShopReReST(max_tasks=max(2, settings['workflows']))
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


class WebShopToolGrad(ToolGradData):
    def __init__(self, workflows=12, steps=4, batch_size=2, num_proposals=2,
                 max_attempts=2, workers=1, temperature=0.7, training=None):
        if workers != 1:
            raise ValueError('Local WebShop generator requires workers=1 (serial model RPC)')
        if workflows < 2:
            raise ValueError('At least two workflows are required for grouped training/validation')
        super().__init__(backend='bfcl', workflows=workflows, steps=steps, batch_size=batch_size,
            num_proposals=num_proposals, max_attempts=max_attempts, workers=workers,
            temperature=temperature, training=training, candidate_tools=2, distractors='random')

    @property
    def method_name(self):
        return 'ToolGrad-WebShop'

    def available(self, context):
        from common import is_validation_group
        rows = context.improve_rows
        ready = bool(rows) and all(r.get('domain') == 'webshop' and r.get('split_role') == 'improve' for r in rows)
        ready = ready and {is_validation_group(r['split_group']) for r in rows} == {False, True}
        return Availability(ready, 'ready' if ready else 'need_webshop_improve_train_and_validation_groups')

    @staticmethod
    def validate_pool(records, rows):
        from .learning_samples import validate_pool
        return validate_pool(records, rows)

    @staticmethod
    def training_config(context, settings, records):
        from .learning import WebShopReReST
        return WebShopReReST.training_config(context, settings, role='student')

    def generate(self, services, directory, **kwargs):
        return generate(services, directory, **kwargs)
