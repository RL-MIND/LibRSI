"""Auditable Re-ReST supervision; reference labels never enter model prompts.

BFCL adaptation: reflection is a conditional next-action policy. Each corrected
episode starts in a fresh environment. Student targets use clean task histories;
Reflector targets use the same histories conditioned on the failed attempt.
"""
import copy
import json
from pathlib import Path

VERSION = 'rerest-bfcl-v1'


def _read(path):
    from common import read_json
    return read_json(Path(path))


def episode_steps(row, episode, *, success=True):
    from common import digest
    from benchmarks.bfcl_multiturn import is_multiturn, verify_trace
    from benchmarks.scoring import response_calls, matches
    episode = Path(episode)
    outcome = _read(episode / 'outcome.json')
    if (outcome.get('error') or str(outcome.get('task_id')) != str(row['task_id'])
            or outcome.get('domain') != 'bfcl' or outcome.get('resolved') is not success):
        raise ValueError('Re-ReST requires a bound, completed episode verdict')
    binding = _read(episode / 'rerest-binding.json')
    if binding['row_sha256'] != digest(row) or binding['model'] != outcome.get('execution_model'):
        raise ValueError('Re-ReST task binding changed')
    if is_multiturn(row):
        path = episode / 'multi-turn-generation.json'
        if not path.exists():
            if success:
                raise ValueError('Successful trajectory missing')
            trace = _read(episode / 'partial-trajectory.json') if (episode / 'partial-trajectory.json').exists() else {}
        else:
            trace = _read(path)
        if success and not verify_trace(row, trace)['valid']:
            raise ValueError('Re-ReST trajectory fails independent execution')
        if not success and path.exists() and not outcome.get('termination'):
            from benchmarks.bfcl_multiturn import assess
            if assess(row, trace['decoded'])['valid'] and outcome.get('detail', {}).get('multi_turn', {}).get('error_type') not in (
                    'multi_turn:step_limit', 'multi_turn:malformed_response'):
                raise ValueError('Claimed failed trajectory independently succeeds')
        steps = trace.get('steps', [])
    else:
        path = episode / 'static-generation.json'
        steps = [_read(path)] if path.exists() else []
        if success and (not steps or not matches(row, response_calls(steps[0]['response']))):
            raise ValueError('Re-ReST answer fails independent checker')
        if not success and steps and not outcome.get('termination'):
            try:
                valid = matches(row, response_calls(steps[0]['response']))
            except (ValueError, SyntaxError, TypeError, KeyError):
                valid = False
            if valid:
                raise ValueError('Claimed failed answer independently succeeds')
    if success and not steps:
        raise ValueError('Empty successful episode')
    return steps, outcome, binding


def failure_context(row, failed_episode):
    steps, outcome, _ = episode_steps(row, failed_episode, success=False)
    # Never serialize the whole row, private state or reference-derived expected
    # values. Only actual model outputs and observed environment outputs/labels.
    return {'attempt': [{'messages': s['messages'], 'response': s['response'],
                         'outputs': s.get('outputs', [])} for s in steps],
            'feedback': {'resolved': False, 'failure_labels': outcome.get('failure_labels', []),
                         'termination': (outcome.get('termination') or {}).get('type')}}


def reflection_messages(messages, failure):
    return [{'role': 'system', 'content':
             'You are a tool-use Reflector. Repair the previous failed attempt using '
             'its observed feedback. Produce ONLY the next assistant response for '
             'the current execution context, following its output format. Do not '
             'invent tool results. The environment will execute your calls. The '
             'previous attempt is training feedback, not the current environment.'},
            {'role': 'user', 'content': json.dumps(
                {'failed_attempt': failure, 'current_context': messages},
                ensure_ascii=False, sort_keys=True)}]


def _files(episode):
    from common import file_sha256
    root = Path(episode).resolve()
    names = ('outcome.json', 'rerest-binding.json', 'static-generation.json',
             'multi-turn-generation.json', 'partial-trajectory.json', 'rerest-calls.json')
    return {str(root / n): file_sha256(root / n) for n in names if (root / n).is_file()}


def samples(row, episode, *, role='student', failed_episode=None):
    from common import digest, public_task
    if row.get('split_role') != 'improve' or row.get('domain') != 'bfcl':
        raise ValueError('Re-ReST only admits Improve BFCL tasks')
    if role not in ('student', 'reflector') or (role == 'reflector' and not failed_episode):
        raise ValueError('Reflector supervision requires failure-conditioned pairs')
    steps, _, binding = episode_steps(row, episode)
    calls = _read(Path(episode) / 'rerest-calls.json')
    source_failure = binding.get('failed_episode')
    # Executed reflection targets must be bound to their actual failure context.
    # Cross-pairs are allowed only for independently sampled Student successes.
    if source_failure and (failed_episode and Path(source_failure).resolve() != Path(failed_episode).resolve()):
        raise ValueError('Cannot relabel an executed reflection with another failure')
    failed_episode = failed_episode or source_failure
    failure = failure_context(row, failed_episode) if failed_episode else None
    result = []
    for index, step in enumerate(steps):
        # Recovery responses can be normalized by the harness; do not train a
        # normalized answer as if it were the raw model output.
        matching = [c for c in calls if c['clean_messages'] == step['messages']
                    and c['response'] == step['response']]
        if not matching:
            continue
        call = matching[-1]
        if call.get('finish_reason') != 'stop':
            continue
        expected = reflection_messages(step['messages'], failure_context(row, source_failure)) if source_failure else step['messages']
        if call['messages'] != expected or call['model'] != binding['model']:
            raise ValueError('Re-ReST completion provenance mismatch')
        prompt = reflection_messages(step['messages'], failure) if role == 'reflector' else step['messages']
        proof = {'alignment_version': VERSION, 'resolved': True, 'role': role,
                 'row': copy.deepcopy(row), 'episode': str(Path(episode).resolve()),
                 'failed_episode': str(Path(failed_episode).resolve()) if failed_episode else None,
                 'step_index': index, 'files': _files(episode)}
        if failed_episode:
            proof['files'].update(_files(failed_episode))
        if source_failure:
            proof['files'].update(_files(source_failure))
        item = {'task': public_task(row), 'category': row['category'],
                'split_group': row['split_group'], 'split_role': 'improve',
                'origin': 'rerest_' + role, 'messages': prompt,
                'target': copy.deepcopy(step['response']), 'tools': None,
                'failure_labels': failure['feedback']['failure_labels'] if failure else [],
                'verification': proof}
        item['sample_id'] = digest([VERSION, item])
        result.append(item)
    return result


def validate_sample(sample, allowed=None, *, role=None):
    from common import file_sha256
    proof = sample['verification']
    row = proof['row']
    if role is not None and proof['role'] != role:
        raise ValueError('Reflector and Student supervision must remain separate')
    if allowed is not None and allowed.get(('bfcl', str(row['task_id']))) != row:
        raise ValueError('Re-ReST task is outside immutable Improve partition')
    for path, sha in proof['files'].items():
        if file_sha256(path) != sha:
            raise ValueError('Re-ReST evidence changed')
    rebuilt = samples(row, proof['episode'], role=proof['role'], failed_episode=proof['failed_episode'])
    if sample not in rebuilt:
        raise ValueError('Re-ReST sample differs from verified execution')
    return True


def readiness(samples, initial_ids, contract):
    """Explicit pooled supervision floors, independent of DeciCo generation rules."""
    from common import is_validation_group
    from strategies.model_policy import qualify
    q = contract['qualification']
    result = qualify(samples, q['min_samples'], q['min_tasks'], q['min_domains'], q['min_failure_types'])
    groups = contract.get('validation_groups')
    train = [s for s in samples if not is_validation_group(s['split_group'], groups)]
    val = [s for s in samples if is_validation_group(s['split_group'], groups)]
    new = sum(s['sample_id'] not in initial_ids for s in train)
    deficits = {'train_groups': int(not train), 'validation_groups': int(not val),
                'new_train_samples': max(0, contract['data_training']['min_new_verified_train_samples'] - new)}
    return {**result, 'ready': result['qualified'] and not any(deficits.values()), 'deficits': deficits}
