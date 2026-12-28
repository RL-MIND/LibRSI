"""Success-only, replay-bound WebShop action supervision and Reflector pairs."""
import copy
import json
from pathlib import Path

from .evaluation import parse_action
from .harness import render
from .evaluation import POLICY
from .io import digest, read, sha256
from .tasks import verify_game

VERSION = 'webshop-rerest-v1'


def reflection_messages(messages, failure):
    return [{'role': 'system', 'content':
             'You are an WebShop shopping-action Reflector. Repair the previous failed attempt using '
             'observed feedback. Return exactly ONE native environment command for the current context. '
             'The previous attempt is evidence, not current world state. Do not invent observations.'},
            {'role': 'user', 'content': json.dumps({'failed_attempt': failure, 'current_context': messages},
                                                ensure_ascii=False, sort_keys=True)}]


def native_retry_messages(messages, failure):
    # Preserve the live role structure: the last user message is the real current observation.
    # Failed observations are historical evidence, never the current world state.
    current = copy.deepcopy(messages)
    if not current or current[0]['role'] != 'system':
        raise ValueError('Native retry requires the original system instruction')
    current[0]['content'] += ('\nRepair your previous failed attempt. The following JSON is historical '
        'evidence only; products, options and buttons must be confirmed in CURRENT observations. '
        'Do not explain or repeat this evidence. Follow the one-command output format above.\n'
        'HISTORICAL_FAILED_ATTEMPT=' + json.dumps(failure, ensure_ascii=False, sort_keys=True)
        + '\nEND_HISTORICAL_EVIDENCE. All subsequent messages describe the current attempt.')
    return current



def assisted_messages(messages, failure, assistance=None):
    if assistance == 'dynmeanbo_native_retry_v1':
        return native_retry_messages(messages, failure)
    if assistance is None:
        return reflection_messages(messages, failure)
    if assistance != 'decico_temporary_harness':
        raise ValueError('Unknown WebShop sampling assistance')
    context = {'feedback': failure['feedback'], 'recent_steps': failure['attempt'][-6:]}
    return [{**messages[0], 'content': messages[0]['content'] +
             '\n\nPrevious attempt feedback (historical, not current state). '
             'Use it to avoid the same failure. Return one native command.\n' +
             json.dumps(context, ensure_ascii=False)}, *messages[1:]]


def episode(row, directory, success):
    directory = Path(directory).resolve()
    trace = read(directory / 'trajectory.json')
    outcome = read(directory / 'outcome.json')
    binding = read(directory / 'rerest-binding.json')
    proof = read(directory / 'replay.json')
    if (row.get('domain') != 'webshop' or row.get('split_role') != 'improve' or
            trace['task'] != row or trace['outcome'] != outcome or outcome.get('complete') is not True or
            outcome.get('error') or outcome.get('resolved') is not success or
            binding['row_sha256'] != digest(row) or binding['model'] != outcome['execution_model'] or
            proof.get('valid') is not True or proof.get('resolved') is not success or
            proof.get('trajectory_sha256') != sha256(directory / 'trajectory.json')):
        raise ValueError('WebShop sample requires an unchanged Improve episode and replay verdict')
    verify_game(row, binding['data_root'])
    executed = [s for s in trace['steps'] if s['environment_executed']]
    if success and (outcome.get('det_reward') != 1.0 or not executed or
            executed[-1]['environment'].get('reward') != 1.0 or
            executed[-1]['environment'].get('success') is not True or
            executed[-1]['environment'].get('done') is not True):
        raise ValueError('WebShop positives require a terminal purchase with full native reward')
    # Rebuild the clean prompt from actual observations, not a caller-supplied transcript.
    def visible(state):
        return state['observation'] + ('\nAvailable actions:\n' + json.dumps(state['available_actions'], ensure_ascii=False)
                                      if trace['available_actions'] else '')
    messages = [{'role': 'system', 'content': render(POLICY, trace.get('harness'))},
                {'role': 'user', 'content': visible(trace['initial'])}]
    for step in trace['steps']:
        if step['messages'] != messages:
            raise ValueError('Trajectory prompt differs from observed execution history')
        if step['environment_executed']:
            if parse_action(step['response']) != step['action']:
                raise ValueError('Action differs from raw model response')
            messages.extend([{'role': 'assistant', 'content': step['response']['content']},
                             {'role': 'user', 'content': visible(step['environment'])}])
        elif step.get('format_error'):
            messages.extend([{'role': 'assistant', 'content': step['response'].get('content') or str(step['response'])},
                             {'role': 'user', 'content': step['format_error']}])
    return trace, binding


def failure_context(row, directory):
    trace, _ = episode(row, directory, False)
    return {'attempt': [{'response': s['response'], 'action': s['action'],
                         'observation': s.get('environment', {}).get('observation'),
                         'format_error': s.get('format_error')} for s in trace['steps']],
            'initial_observation': trace['initial']['observation'],
            'feedback': {'resolved': False, 'termination': trace['outcome']['termination'],
                         'failure_labels': trace['outcome']['failure_labels']}}


def files(directory):
    root = Path(directory).resolve()
    return {str(root / n): sha256(root / n) for n in
            ('trajectory.json', 'outcome.json', 'replay.json', 'rerest-binding.json', 'rerest-calls.json')}


def samples(row, directory, *, role='student', failed_episode=None):
    if role not in ('student', 'reflector') or (role == 'reflector' and not failed_episode):
        raise ValueError('Reflector samples require a same-task failed attempt')
    trace, binding = episode(row, directory, True)
    source_failure = binding.get('failed_episode')
    if source_failure and failed_episode and Path(source_failure).resolve() != Path(failed_episode).resolve():
        raise ValueError('Executed reflection cannot be relabeled with another failure')
    failed_episode = failed_episode or source_failure
    failure = failure_context(row, failed_episode) if failed_episode else None
    calls = read(Path(directory) / 'rerest-calls.json')
    result = []
    for i, step in enumerate(trace['steps']):
        if not step['environment_executed'] or step['usage'].get('finish_reason') != 'stop':
            continue
        actual = assisted_messages(step['messages'], failure, binding.get('assistance')) if source_failure else step['messages']
        if not any(c['clean_messages'] == step['messages'] and c['messages'] == actual and
                   c['response'] == step['response'] and c['model'] == binding['model'] and
                   c['request_sha256'] == step['request_sha256'] for c in calls):
            raise ValueError('No matching raw completion provenance')
        proof = {'alignment_version': VERSION, 'role': role, 'row': copy.deepcopy(row),
                 'resolved': True, 'episode': str(Path(directory).resolve()),
                 'failed_episode': str(Path(failed_episode).resolve()) if failed_episode else None,
                 'step_index': i, 'files': files(directory)}
        if failed_episode:
            proof['files'].update(files(failed_episode))
        sample = {'task': {'domain': 'webshop', 'task_id': row['task_id']}, 'category': row['category'],
                  'split_role': 'improve', 'split_group': row['split_group'], 'origin': 'webshop_' + role,
                  'messages': reflection_messages(step['messages'], failure) if role == 'reflector' else step['messages'],
                  'target': copy.deepcopy(step['response']), 'tools': None,
                  'failure_labels': failure['feedback']['failure_labels'] if failure else [], 'verification': proof}
        sample['sample_id'] = digest([VERSION, sample])
        result.append(sample)
    return result


def validate_sample(sample, allowed=None, *, role='student'):
    proof = sample['verification']
    if sample.get('origin') == 'webshop_toolgrad' or proof.get('alignment_version') == 'toolgrad-webshop-v1':
        if role != 'student':
            raise ValueError('ToolGrad supervision cannot enter the Reflector pool')
        from .toolgrad import validate_sample as validate_toolgrad
        return validate_toolgrad(sample, allowed)
    row = proof['row']
    if proof['alignment_version'] != VERSION or proof['role'] != role:
        raise ValueError('Student and Reflector supervision must remain separate')
    if allowed is not None and allowed.get(('webshop', str(row['task_id']))) != row:
        raise ValueError('Sample is outside the immutable Improve partition')
    if any(sha256(p) != h for p, h in proof['files'].items()):
        raise ValueError('WebShop sample evidence changed')
    if sample not in samples(row, proof['episode'], role=role, failed_episode=proof['failed_episode']):
        raise ValueError('WebShop training sample differs from verified execution')
    return True


def validate_pool(records, rows, role='student'):
    allowed = {('webshop', str(r['task_id'])): r for r in rows}
    if len({s['sample_id'] for s in records}) != len(records):
        raise ValueError('Duplicate sample identity')
    for sample in records:
        validate_sample(sample, allowed, role=role)


def category_weights(records, priorities=(), factor=1.0):
    """Equal category mass, failure reweighting strictly within each category."""
    categories = {s['category'] for s in records}
    factors = [factor if set(priorities) & set(s.get('failure_labels', [])) else 1.0 for s in records]
    totals = {c: sum(w for s, w in zip(records, factors) if s['category'] == c) for c in categories}
    return [w / totals[s['category']] / len(categories) for s, w in zip(records, factors)]
