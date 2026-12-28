"""Improve-only demonstrations and unfiltered Student self-play pairs."""
import copy
import json


def demonstrations(rows):
    from common import digest, require_role
    from benchmarks.bfcl_tasks import replay_samples
    examples = []
    seen = set()
    for row in rows:
        require_role(row, 'improve')
        if row.get('domain') != 'bfcl':
            raise ValueError('SPIN supports BFCL Improve demonstrations')
        for sample in replay_samples(row):
            value = dict(task_id=str(row['task_id']), split_role='improve', split_group=row['split_group'],
                         category=row['category'], messages=copy.deepcopy(sample['messages']),
                         real=copy.deepcopy(sample['target']), sample_id=sample['sample_id'])
            value['example_id'] = digest(value)
            if value['example_id'] not in seen:
                examples.append(value)
                seen.add(value['example_id'])
    return examples


def balanced_limit(examples, maximum):
    """Round-robin task prefixes, independent of rewards and output quality."""
    groups = {}
    for value in examples:
        groups.setdefault(value['task_id'], []).append(value)
    result = []
    depth = 0
    while len(result) < maximum:
        current = [group[depth] for group in groups.values() if depth < len(group)]
        if not current:
            break
        result.extend(current[:maximum - len(result)])
        depth += 1
    return copy.deepcopy(result)


def make_pair(example, response, opponent, round_index):
    from common import digest
    if (not isinstance(response, dict) or response.get('role') != 'assistant'
            or not isinstance(response.get('content'), str)):
        raise ValueError('SPIN needs a raw assistant completion; no judge/filter/repair is used')
    value = {**copy.deepcopy(example), 'generated': copy.deepcopy(response),
             'opponent': copy.deepcopy(opponent), 'spin_round': round_index}
    value['pair_id'] = digest(value)
    return value


def validate_pair(pair, allowed):
    from common import digest
    example = allowed.get(pair.get('example_id'))
    if example is None or any(pair.get(k) != v for k,v in example.items()):
        raise ValueError('SPIN pair differs from its immutable Improve demonstration')
    if pair.get('split_role') != 'improve' or type(pair.get('spin_round')) is not int:
        raise ValueError('Invalid SPIN pair provenance')
    if pair.get('pair_id') != digest({k:v for k,v in pair.items() if k != 'pair_id'}):
        raise ValueError('SPIN pair hash changed')
    generated = pair.get('generated', {})
    if generated.get('role') != 'assistant' or not isinstance(generated.get('content'),str):
        raise ValueError('Invalid raw Student completion')


def encode_pair(tokenizer, pair, max_length):
    from modeling.encoding import normalize_template_messages, CHAT_TEMPLATE_KWARGS
    messages = normalize_template_messages(pair['messages'])
    kwargs = dict(tokenize=False, **CHAT_TEMPLATE_KWARGS)
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    if not prompt_ids:
        raise ValueError('SPIN prompt is empty')
    result = {'pair_id': pair['pair_id']}
    for name in ('real', 'generated'):
        if name=='generated' and pair[name].get('_rsi_raw_prefix'):
            # Preserve the sampled prefix likelihood; never invent an EOS token.
            full = prompt + pair[name]['content']
        elif not pair[name].get('tool_calls') and isinstance(pair[name].get('content'), str):
            # Treat raw completion text as opaque: Qwen's template otherwise
            # reparses literal </think> inside a sampled answer and moves text
            # into the reasoning channel, changing the conditioning prefix.
            empty = tokenizer.apply_chat_template(messages + [{'role':'assistant','content':''}], **kwargs)
            if not empty.startswith(prompt):
                raise ValueError('SPIN empty assistant template changed the shared prompt prefix')
            full = prompt + pair[name]['content'] + empty[len(prompt):]
        else:
            full = tokenizer.apply_chat_template(normalize_template_messages(messages + [pair[name]]), **kwargs)
        if not full.startswith(prompt):
            raise ValueError('SPIN chat template changed the shared prompt prefix')
        ids = tokenizer(full[len(prompt):], add_special_tokens=False)['input_ids']
        if not ids:
            raise ValueError('SPIN response has no tokens')
        if len(prompt_ids) + len(ids) > max_length:
            raise OverflowError('SPIN pair exceeds training window; neither prompt nor answer is truncated')
        result[name] = {'input_ids': prompt_ids + ids, 'labels': [-100]*len(prompt_ids) + ids}
    return result
