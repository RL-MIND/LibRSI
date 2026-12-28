"""Strict generation schema for shared restricted HarnessPatch semantics."""
import json


def contract_from_messages(messages):
    _, separator, text = messages[-1]['content'].partition('\n')
    if not separator:
        raise ValueError('Missing explicit Meta Harness proposal contract')
    contract = json.loads(text)
    required = {'parent_genome_id', 'hypothesis', 'operations', 'expected_effect', 'risks', 'evidence_refs'}
    if set(contract['required_fields']) != required:
        raise ValueError('Unexpected patch protocol')
    if not contract['evidence']:
        raise ValueError('Patch requires Improve evidence')
    return contract


def response_format(messages):
    contract = contract_from_messages(messages)

    def obj(properties):
        return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}

    def text(limit):
        return {'type': 'string', 'minLength': 1, 'maxLength': limit}

    def array(item, minimum, maximum):
        return {'type': 'array', 'items': item, 'minItems': minimum, 'maxItems': maximum}

    memory = obj({'kind': {'type': 'string', 'enum': contract['memory_kinds']}, 'content': text(500)})
    operations = []
    for operation in contract['operations']:
        if operation == 'set_workflow_steps': value = array(text(600), 0, 10)
        elif operation == 'set_tool_notes': value = {'type':'object','additionalProperties':{'type':'string','maxLength':3000}}
        else: value = {'type': 'string', 'maxLength': 8000} if operation == 'append_system_prompt' else array(memory, 0, 8)
        operations.append(obj({'op': {'type': 'string', 'enum': [operation]}, 'value': value}))
    schema = obj({'parent_genome_id': {'type': 'string', 'enum': [contract['parent_genome_id']]},
                  'hypothesis': text(2000), 'operations': array({'anyOf': operations}, 1, 8),
                  'expected_effect': text(2000), 'risks': array(text(1000), 1, 10),
                  'evidence_refs': array({'type': 'string', 'enum': [item['ref'] for item in contract['evidence']]},
                                         1, len(contract['evidence']))})
    return {'type': 'json_schema', 'json_schema': {'name': 'webshop_harness_patch_v1', 'strict': True, 'schema': schema}}
