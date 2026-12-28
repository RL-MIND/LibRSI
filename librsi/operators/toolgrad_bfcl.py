"""Answer-first ToolGrad over isolated BFCL Improve simulator scenarios."""
import copy
import json
from pathlib import Path

from .toolgrad_backend import ToolBenchBackend, cached
from .toolgrad_core import generate as build_workflow, usable_response

VERSION = 'toolgrad-bfcl-v1'


class WorkflowReplayError(ValueError):
    pass


def isolated_environment(scene):
    from benchmarks.bfcl_multiturn import Environment
    # Upstream long-context fixtures may be attached by reference. Copy the
    # fully initialized environment, including RNG state, before executing calls.
    env = Environment(scene)
    for name, instance in env.instances.items():
        if name != 'MathAPI':
            instance.__dict__.update(copy.deepcopy(vars(instance)))
    return env


def scenarios(rows):
    from benchmarks.bfcl_multiturn import is_multiturn
    return [r for r in rows if r.get('domain') == 'bfcl' and r.get('split_role') == 'improve'
            and is_multiturn(r)]


def scenario(row):
    from benchmarks.bfcl_multiturn import tools_at
    # Neither original questions nor reference calls enter the generation input.
    return {**{k: copy.deepcopy(row[k]) for k in
        ('category', 'initial_config', 'involved_classes')}, 'tools': copy.deepcopy(tools_at(row, 0))}


def ordered_steps(workflow):
    steps = [s for chain in workflow['chains'].values() for s in chain]
    return sorted(steps, key=lambda s: s['sequence'])


def call_of(step):
    return {'name': step['name'], 'arguments': step['arguments']}


class BFCLBackend(ToolBenchBackend):
    def __init__(self, scene, **kwargs):
        super().__init__(**kwargs)
        self.scene, self.prefix = copy.deepcopy(scene), []

    def begin_step(self, workflow):
        self.prefix = copy.deepcopy(ordered_steps(workflow))

    def complete(self, stage, instruction, payload, directory, seed):
        if stage == 'propose':
            payload = {**payload, 'initial_environment': self.scene['initial_config']}
        return super().complete(stage, instruction, payload, directory, seed)

    def execute(self, tool, arguments, directory):
        from benchmarks.bfcl_multiturn import Environment
        from common import digest
        allowed = {t['function']['name'] for t in self.scene['tools']}
        name = tool['schema']['function']['name']
        request = {'backend': VERSION, 'scenario_sha256': digest(self.scene),
                   'prefix': [call_of(s) for s in self.prefix], 'name': name, 'arguments': arguments}
        def invoke():
            # Every proposal/retry gets a fresh simulator. Rejected calls never
            # mutate another proposal or the committed workflow state.
            env = isolated_environment(self.scene)
            for step in self.prefix:
                output = env.execute([call_of(step)], allowed)[0]
                if output != step['output']:
                    raise WorkflowReplayError('BFCL committed prefix is not reproducible')
            return env.execute([{'name': name, 'arguments': arguments}], allowed)[0]
        return cached(directory, request, invoke)


def samples(bundle_path):
    from common import digest, file_sha256, read_json
    from benchmarks.bfcl_multiturn import Environment, POLICY
    bundle_path = Path(bundle_path).resolve()
    b = read_json(bundle_path)
    from .toolgrad_simulator_catalog import VERSION as AUX_VERSION, validate_source
    auxiliary = b.get('format') == AUX_VERSION
    if auxiliary:
        validate_source(b)
    scene, generated = b['scenario'], b['generated']
    workflow = generated['workflow']
    steps = ordered_steps(workflow)
    if not steps:
        return []
    # Rebuild each update, ensuring rejected branches cannot enter supervision.
    current = {'chains': {}, 'query': '', 'response': ''}
    selected = []
    for event in generated['trace']:
        if event['before'] != current:
            raise ValueError('Discontinuous BFCL ToolGrad trace')
        if event['after'] != current:
            choice = event['selection']
            report = next(r for r in event['reports'] if r['id'] == choice['id'])
            if report['success'] is not True:
                raise ValueError('Unsuccessful BFCL call selected')
            selected.append(report['step'])
            if ordered_steps(event['after']) != selected:
                raise ValueError('BFCL workflow changed outside selected extensions')
        current = event['after']
    if current != workflow or steps != selected:
        raise ValueError('Final BFCL workflow mismatch')
    env = isolated_environment(scene)
    allowed = {t['function']['name'] for t in scene['tools']}
    messages = [{'role': 'system', 'content': POLICY + ' Tool specifications:\n' +
                 json.dumps(scene['tools'], ensure_ascii=False, sort_keys=True)},
                {'role': 'user', 'content': workflow['query']}]
    result, prefix = [], []
    for index in range(len(steps) + 1):
        calls = [call_of(steps[index])] if index < len(steps) else []
        target = {'role': 'assistant', 'content': json.dumps(calls, ensure_ascii=False, sort_keys=True)}
        proof = {'alignment_version': AUX_VERSION if auxiliary else VERSION, 'resolved': True, 'benchmark_score_claim': False,
            'bundle': str(bundle_path), 'bundle_sha256': file_sha256(bundle_path), 'step_index': index}
        item = {'origin': 'toolgrad_student', 'task': {'domain': 'toolgrad' if auxiliary else 'bfcl',
            'task_id': 'toolgrad-bfcl-' + digest([b['source'], workflow['query'], [call_of(s) for s in steps]])},
            'category': 'simulator_workflow' if auxiliary else scene['category'], 'split_role': 'improve', 'split_group': b['source']['split_group'],
            'messages': copy.deepcopy(messages), 'target': target, 'tools': None,
            'failure_labels': [], 'verification': proof}
        item['sample_id'] = digest([proof['alignment_version'], item['split_group'], item['messages'], target])
        result.append(item)
        if calls:
            step = steps[index]
            actual = env.execute(calls, allowed)[0]
            req_path = Path(step['receipt']).with_name('request.json')
            receipt, req = read_json(step['receipt']), read_json(req_path)
            expected = {'backend': VERSION, 'scenario_sha256': digest(scene), 'prefix': prefix,
                        'name': step['name'], 'arguments': step['arguments']}
            if actual != step['output']:
                raise WorkflowReplayError('BFCL selected workflow replay differs from recorded output')
            if (actual != receipt or not usable_response(actual)
                or step.get('success') is not True or req['request'] != expected
                or req['result_sha256'] != digest(receipt)):
                raise ValueError('BFCL ToolGrad simulator replay or receipt mismatch')
            prefix.extend(calls)
            messages += [target, {'role': 'user', 'content': 'Tool results: ' + json.dumps([actual], ensure_ascii=False)}]
    return result


def validate_sample(value, allowed=None):
    from common import digest, file_sha256, read_json
    proof = value['verification']
    if file_sha256(proof['bundle']) != proof['bundle_sha256']:
        raise ValueError('BFCL ToolGrad bundle changed')
    b = read_json(proof['bundle'])
    from .toolgrad_simulator_catalog import VERSION as AUX_VERSION, validate_source
    if b.get('format') == AUX_VERSION:
        validate_source(b)
    elif allowed is not None:
        source = b['source']
        row = allowed.get(('bfcl', str(source['task_id'])))
        if (row is None or row.get('split_role') != 'improve' or digest(row) != source['sha256']
            or row['split_group'] != source['split_group'] or scenario(row) != b['scenario']):
            raise ValueError('BFCL ToolGrad source is outside unchanged Improve partition')
    rebuilt = samples(proof['bundle'])
    if value not in rebuilt:
        raise ValueError('BFCL ToolGrad supervision differs from executed workflow')
    return True


def generate(services, directory, *, settings, seed, auxiliary=False, **unused):
    from common import digest, write_json
    from .toolgrad_simulator_catalog import environments, CATALOG_SHA256, VERSION as AUX_VERSION
    candidates = environments() if auxiliary else scenarios(services.context.improve_rows)
    rows = services.context.config.get('_operator_v1_workflow_rows') or sorted(candidates, key=lambda r: digest([seed, r['task_id']]))
    if not rows:
        raise ValueError('BFCL ToolGrad needs executable Improve multi-turn scenarios')
    if settings['negative_ratio']:
        raise ValueError('BFCL trajectory profile does not support fabricated refusal examples')
    directory = Path(directory)
    records = []
    totals = {'backend': AUX_VERSION if auxiliary else VERSION, 'requested_workflows': settings['workflows'], 'successful_workflows': 0,
              'api_calls': 0, 'selected_api_calls': 0, 'llm_calls': 0,
              'prompt_tokens': 0, 'completion_tokens': 0,
              'unknown_prompt_tokens_calls': 0, 'unknown_completion_tokens_calls': 0,
              'llm_rejected_requests': 0,
              'candidate_tools': 'all_tools_available_at_initial_turn', 'settings': settings}
    for index in range(settings['workflows']):
        row = rows[index % len(rows)]
        scene = scenario(row)
        catalog = [{'schema': tool} for tool in scene['tools']]
        backend = BFCLBackend(scene, temperature=settings['temperature'],
            student_state=copy.deepcopy(services.context.state) if getattr(getattr(services, 'context', None), 'config', {}).get('inference_mode') == 'student_only' else None)
        where = directory / 'workflows' / str(index)
        from common import read_json
        failure_path = where / 'workflow-failure.json'
        binding = digest([scene, seed + index, settings])
        generated, compiled = None, []
        if failure_path.exists():
            if read_json(failure_path)['binding'] != binding:
                raise ValueError('Failed workflow identity changed')
        else:
            try:
                generated = build_workflow(catalog, backend, where, seed=seed + index,
                    **{k: settings[k] for k in ('steps', 'batch_size', 'num_proposals', 'max_attempts', 'workers')})
                bundle = {'format': AUX_VERSION if auxiliary else VERSION, 'scenario': scene,
                          'source': {'task_id': row['task_id'], 'sha256': digest(row), 'split_group': row['split_group']},
                          'generated': generated}
                if auxiliary:
                    bundle['source'] = {'catalog_sha256': CATALOG_SHA256,
                                        'scene_id': digest(scene), 'split_group': row['split_group']}
                write_json(where / 'bundle.json', bundle)
                compiled = samples(where / 'bundle.json')
            except WorkflowReplayError as exc:
                write_json(failure_path, {'binding': binding, 'kind': 'simulator_replay_mismatch',
                    'error': str(exc), 'excluded_from_training': True})
                generated, compiled = None, []
        records.extend(compiled)
        totals['successful_workflows'] += bool(compiled)
        if generated is None:
            totals['failed_workflows'] = totals.get('failed_workflows', 0) + 1
            for key, value in backend.totals().items():
                totals[key] = totals.get(key, 0) + value
            write_json(directory / 'progress.json', {**totals, 'completed_workflows': index + 1})
            continue
        totals['selected_api_calls'] += len(ordered_steps(generated['workflow']))
        totals['api_calls'] += sum('receipt' in a for event in generated['trace']
            for report in event.get('reports', []) for a in report['attempts'])
        for key, value in backend.totals().items():
            totals[key] = totals.get(key, 0) + value
        write_json(directory / 'progress.json', {**totals, 'completed_workflows': index + 1})
    totals['generation_pass_rate'] = totals['successful_workflows'] / settings['workflows']
    totals['generated_samples'] = len(records)
    write_json(directory / 'summary.json', totals)
    return records, totals
