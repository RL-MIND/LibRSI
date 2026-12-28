"""Validate BFCL learning samples against audited improve tasks and saved proofs."""
import json

from common import public_task, require_role


def validate_pool(samples, rows, synthetic_registry=None):
    allowed = {(r['domain'], str(r['task_id'])): r for r in rows}
    for sample in samples:
        require_role(sample, 'improve')
        if sample.get('origin') == 'toolgrad_student' or sample['task']['domain'] == 'toolgrad':
            from librsi.operators.toolgrad_samples import validate_sample
            validate_sample(sample, allowed)
            continue
        if sample['task']['domain'] != 'bfcl':
            raise ValueError('Only BFCL samples may enter the learning pool')
        origin = sample.get('origin')
        if origin in ('rerest_student', 'rerest_reflector'):
            from librsi.operators.rerest_samples import validate_sample
            validate_sample(sample, allowed, role='student')
        elif origin in ('bfcl_teacher_generated', 'bfcl_student_generated', 'bfcl_correction', 'bfcl_replay'):
            from benchmarks.bfcl_tasks import validate_sample
            validate_sample(sample, allowed)
        elif origin == 'bfcl_repair':
            from benchmarks.repair import validate_sample
            validate_sample(sample, allowed)
        elif sample.get('verification', {}).get('alignment_version') == 'static-v1':
            from benchmarks.training import sample as gold_sample
            row = allowed.get(('bfcl', str(sample['task']['task_id'])))
            if row is None or sample != gold_sample(row):
                raise ValueError('Static supervision differs from audited improve labels')
        else:
            raise ValueError('Unrecognized BFCL learning sample proof')
    return samples


def normalized_response(message, include_ids=True):
    calls = message.get('tool_calls') or []
    if not calls:
        return {'content': message.get('content') or '', 'tool_calls': []}
    normalized = []
    for call in calls:
        fn = call.get('function', call)
        arguments = fn.get('arguments')
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            raise ValueError('Tool arguments must be a JSON object')
        normalized.append({'id': call.get('id') if include_ids else None,
                           'name': fn.get('name'), 'arguments': arguments})
    return {'content': None, 'tool_calls': normalized}

def _semantic_context(messages):
    """Deduplicate equivalent contexts without depending on random call IDs."""
    result, identifiers = [], {}
    for message in messages:
        item = dict(message)
        if item.get('tool_calls'):
            calls = normalized_response(item)['tool_calls']
            for call in calls:
                identifiers.setdefault(call['id'], f'call_{len(identifiers)}')
                call['id'] = identifiers[call['id']]
            item['tool_calls'] = calls
        if 'tool_call_id' in item:
            item['tool_call_id'] = identifiers.get(item['tool_call_id'], item['tool_call_id'])
        result.append(item)
    return result
