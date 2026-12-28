"""Frozen one-action baseline; no model loading, training, or service switching."""
from collections import defaultdict
import copy
import math
from pathlib import Path
import time

from . import VERSION
from .env import WorkerEnvironment
from .io import digest, read, sha256, write
from .tasks import load, subset, verify_game

POLICY = '''You control an agent in a household text environment. Complete the
given task using only observations returned by the environment. Reply with exactly
one environment command on one line, with no explanation, quotes or code fence.
Commands include: look; inventory; go to <receptacle>; open <receptacle>;
close <receptacle>; take <object> from <receptacle>; move <object> to <receptacle>;
clean <object> with <receptacle>; heat <object> with <receptacle>;
cool <object> with <receptacle>; use <object>.
Use the exact numbered object and receptacle names from observations.
The environment determines when the task is complete.'''


def parse_action(message):
    text = message.get('content')
    if (message.get('tool_calls') or not isinstance(text, str) or not text.strip()
            or '\n' in text.strip() or '\r' in text.strip() or '```' in text
            or len(text.strip()) > 500):
        raise ValueError('Reply with exactly one plain-text environment command on one line.')
    return text.strip()


class OpenAICompletion:
    """Read-only access to an already served model. No retries or repair calls."""
    def __init__(self, api_base, model, timeout=120, max_output_tokens=None):
        import httpx
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.http = httpx.Client(base_url=api_base.rstrip('/') + '/', timeout=timeout)

    def check(self):
        response = self.http.get('models')
        response.raise_for_status()
        ids = [item['id'] for item in response.json()['data']]
        if self.model not in ids:
            raise ValueError('Requested model is not served: ' + self.model)
        return {'model': self.model, 'served_ids': ids}

    def __call__(self, messages, *, seed, temperature, directory, timeout, response_format=None,
                 top_p=None, top_k=None):
        payload = {'model': self.model, 'messages': messages, 'seed': seed,
                   'temperature': temperature, 'stream': False,
                   'chat_template_kwargs': {'enable_thinking': False}}
        if response_format is not None:payload['response_format']=response_format
        if self.max_output_tokens is not None:payload['max_tokens']=self.max_output_tokens
        if top_p is not None:payload['top_p']=top_p
        if top_k is not None:payload['top_k']=top_k
        write(Path(directory) / 'request.json', payload)
        began = time.monotonic()
        # Any transport failure aborts the run. Never silently retry an ambiguous request.
        # Proposal roles get the frozen 1800-second transport allowance; actions keep their episode-bounded timeout.
        if self.max_output_tokens == 8192: timeout = 1800
        response = self.http.post('chat/completions', json=payload, timeout=timeout)
        response.raise_for_status()
        body = response.json()
        write(Path(directory) / 'response.json', body)
        if body.get('model') != self.model:
            raise ValueError('Completion model identity differs from requested model')
        choice = body['choices'][0]
        return choice['message'], {**(body.get('usage') or {}),
                                   'finish_reason': choice.get('finish_reason'),
                                   'seconds': time.monotonic() - began}, digest(payload)

    def close(self):
        self.http.close()


def run_episode(row, *, data_root, output, completion, model, model_seed=42,
                env_seed=42, max_steps=50, seconds=1200, request_timeout=120,
                temperature=0.0, available_actions=False, environment=None, env_python=None,
                harness=None):
    from .harness import render
    system_prompt = render(POLICY, harness)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    verify_game(row, data_root)
    env = environment or WorkerEnvironment(python=env_python, log_dir=output)
    began = time.monotonic()
    steps, messages = [], []
    trace = {'version': VERSION, 'task': row, 'env_seed': env_seed, 'max_steps': max_steps,
             'model': model, 'model_seed': model_seed, 'temperature': temperature,
             'available_actions': available_actions, 'policy': POLICY, 'steps': steps}
    if harness is not None:
        trace.update(harness=copy.deepcopy(harness), harness_sha256=digest(harness), system_prompt=system_prompt)
    result = {'task_id': row['task_id'], 'domain': 'alfworld', 'benchmark': 'alfworld',
              'category': row['category'], 'split_group': row['split_group'],
              'split_role': row['split_role'], 'model_seed': model_seed,
              'resolved': None, 'det_reward': None, 'complete': False, 'failure_labels': [],
              'model_calls': 0, 'environment_steps': 0, 'invalid_format_attempts': 0,
              'input_tokens': 0, 'output_tokens': 0, 'usage_complete': True,
              'execution_model': model, 'episode_dir': str(output.resolve())}
    def visible(state):
        observation = state['observation']
        if available_actions:
            observation += '\nAvailable actions:\n' + '\n'.join(state['available_actions'])
        return observation
    def save():
        write(output / 'trajectory.json', trace)
    try:
        initial = env.reset(task=row, data_root=data_root, seed=env_seed, max_steps=max_steps)
        trace['initial'] = initial
        if initial['success']:
            raise ValueError('Task is already successful at reset')
        if harness and harness.get('reasoningbank'):
            from .campaign import bootstrap
            bootstrap()
            from harness.reasoningbank_context import render_context
            memory=render_context(harness['reasoningbank'],{'messages':[{'role':'user','content':initial['observation']}]})
            if memory:system_prompt += '\n\n'+memory
            trace['system_prompt']=system_prompt
        messages = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': visible(initial)}]
        save()
        result['resolved'], result['det_reward'] = False, 0.0
        result['termination'] = 'step_limit'
        for index in range(max_steps):
            remaining = seconds - (time.monotonic() - began)
            if remaining <= 0:
                result['termination'] = 'episode_time_limit'
                break
            seed = int(digest([model_seed, row['task_id'], index])[:8], 16) % 2**31
            request = {'index': index, 'messages': copy.deepcopy(messages), 'seed': seed}
            trace['pending_request'] = request
            save()
            result['model_calls'] += 1
            message, usage, request_sha = completion(messages, seed=seed, temperature=temperature,
                directory=output / 'calls' / f'{index:03d}', timeout=min(request_timeout, remaining))
            step = {**request, 'response': copy.deepcopy(message), 'usage': usage, 'request_sha256': request_sha,
                    'action': None, 'environment_executed': False}
            steps.append(step)
            trace.pop('pending_request', None)
            for name, field in [('prompt_tokens', 'input_tokens'), ('completion_tokens', 'output_tokens')]:
                value = usage.get(name)
                if type(value) is int and value >= 0:
                    result[field] += value
                else:
                    result['usage_complete'] = False
            if usage.get('finish_reason') != 'stop':
                result['termination'] = 'incomplete_generation'
                save()
                break
            if time.monotonic() - began >= seconds:
                result['termination'] = 'episode_time_limit'
                save()
                break
            try:
                action = parse_action(message)
            except ValueError as exc:
                result['invalid_format_attempts'] += 1
                step['format_error'] = str(exc)
                # Keep the literal draft as text, without unexecuted tool-call protocol fields.
                messages.extend([{'role': 'assistant', 'content': message.get('content') or str(message)},
                                 {'role': 'user', 'content': str(exc)}])
                save()
                continue
            step['action'] = action
            save()
            state = env.step(action)
            step.update(environment_executed=True, environment=state)
            result['environment_steps'] += 1
            messages.extend([{'role': 'assistant', 'content': message['content']},
                             {'role': 'user', 'content': visible(state)}])
            save()
            if state['success']:
                result.update(resolved=True, det_reward=1.0, termination='success')
                break
            if state['done']:
                result['termination'] = 'environment_terminated'
                break
        if not result['resolved']:
            result['failure_labels'] = ['alfworld:' + result['termination']]
        result['complete'] = True
    except Exception as exc:
        # Infra/malformed server response is missing evidence, never a zero score.
        result.update(resolved=None, det_reward=None, complete=False, usage_complete=False,
                      error={'type': type(exc).__name__, 'message': str(exc)}, termination='infrastructure_error')
    finally:
        env.close()
        result['seconds'] = time.monotonic() - began
        trace['outcome'] = result
        save()
        write(output / 'outcome.json', result)
    return result


def replay(episode, data_root, *, env_python=None, environment=None):
    root = Path(episode)
    trace = read(root / 'trajectory.json')
    if trace['version'] != VERSION:
        raise ValueError('Unknown trajectory version')
    env = environment or WorkerEnvironment(python=env_python, log_dir=root / 'replay')
    try:
        current = env.reset(task=trace['task'], data_root=data_root,
                            seed=trace['env_seed'], max_steps=trace['max_steps'])
        if current != trace['initial']:
            raise ValueError('Initial environment differs from recorded execution')
        for step in trace['steps']:
            if step['environment_executed']:
                if parse_action(step['response']) != step['action']:
                    raise ValueError('Saved action differs from model response')
                current = env.step(step['action'])
                if current != step['environment']:
                    raise ValueError('Environment replay mismatch at step ' + str(step['index']))
        if trace['outcome']['complete'] is not True or current['success'] != trace['outcome']['resolved']:
            raise ValueError('Unscored or inconsistent final verdict')
        result = {'valid': True, 'resolved': current['success'], 'trajectory_sha256': sha256(root / 'trajectory.json')}
        write(root / 'replay.json', result)
        return result
    finally:
        env.close()


def summarize(results, expected):
    complete = bool(results) and len(results) == expected and all(r['complete'] for r in results)
    tasks = defaultdict(list)
    categories = defaultdict(list)
    for result in results:
        if result['complete']:
            tasks[result['task_id']].append(result)
    for values in tasks.values():
        categories[values[0]['category']].append(sum(r['resolved'] for r in values) / len(values))
    by_type = {key: sum(values) / len(values) for key, values in categories.items()}
    return {'version': VERSION, 'complete': complete, 'expected_episodes': expected,
            'executed_episodes': len(results), 'scored_episodes': sum(r['complete'] for r in results),
            'task_success_rate': (sum(sum(r['resolved'] for r in rs) / len(rs) for rs in tasks.values()) / len(tasks)) if complete else None,
            'macro_task_type_success_rate': sum(by_type.values()) / len(by_type) if complete else None,
            'by_task_type': by_type if complete else {},
            'model_calls': sum(r['model_calls'] for r in results),
            'environment_steps': sum(r['environment_steps'] for r in results),
            'input_tokens': sum(r['input_tokens'] for r in results),
            'output_tokens': sum(r['output_tokens'] for r in results),
            'usage_complete': all(r['usage_complete'] for r in results),
            'seconds': sum(r['seconds'] for r in results), 'results': results}


from librsi.experiment_timing import timed_experiment


@timed_experiment
def evaluate(partition, data_root, output, *, model, api_base, role='improve', per_type=None,
             seeds=(42,), env_python=None, max_steps=50, seconds=1200, request_timeout=120,
             available_actions=False, temperature=0.0, final=False, harness=None):
    from .harness import validate
    artifact = validate(read(harness)) if harness else None
    if role == 'sealed_test' and not final:
        raise ValueError('Sealed test requires explicit --final after freezing the experiment')
    if (type(max_steps) is not int or max_steps < 1
            or any(not math.isfinite(x) or x <= 0 for x in (seconds, request_timeout))
            or not math.isfinite(temperature) or not 0 <= temperature <= 2
            or not seeds or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Invalid execution budgets/seeds')
    rows, manifest = load(partition, role)
    rows = subset(rows, per_type)
    if not rows:
        raise ValueError('No tasks selected')
    for row in rows:
        verify_game(row, data_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    binding = {'version': VERSION, 'partition_sha256': sha256(Path(partition) / 'manifest.json'),
               'model': model, 'api_base': api_base, 'role': role, 'model_seeds': list(seeds),
               'env_seed': manifest['seed'], 'max_steps': max_steps, 'seconds': seconds,
               'request_timeout': request_timeout, 'available_actions': available_actions,
               'temperature': temperature, 'task_ids': [r['task_id'] for r in rows],
               'per_type_group_limit': per_type, 'policy': POLICY,
               'source_sha256': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    write(output / 'run.json', binding)
    if artifact is not None:
        binding.update(harness=artifact, harness_sha256=digest(artifact))
        write(output / 'run.json', binding)
    results = []
    expected = len(rows) * len(seeds)
    client = OpenAICompletion(api_base, model, request_timeout)
    try:
        write(output / 'served-model.json', client.check())
        for seed in seeds:
            for row in rows:
                result = run_episode(row, data_root=data_root, output=output / f'seed-{seed}' / row['task_id'],
                    completion=client, model=model, model_seed=seed, env_seed=manifest['seed'],
                    max_steps=max_steps, seconds=seconds, request_timeout=request_timeout,
                    temperature=temperature, available_actions=available_actions, env_python=env_python,
                    harness=artifact)
                results.append(result)
                write(output / 'summary.json', summarize(results, expected))
                if not result['complete']:
                    return summarize(results, expected)
        return summarize(results, expected)
    finally:
        client.close()
        write(output / 'summary.json', summarize(results, expected))
