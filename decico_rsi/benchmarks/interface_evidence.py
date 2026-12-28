"""Recover observed BFCL interfaces from saved requests, never from gold answers."""
import json
from pathlib import Path
from common import digest, file_sha256, read_json


def static_context(tools, policy):
    if not isinstance(tools, list):
        raise ValueError('BFCL observed tools must be a list')
    descriptions, parameters = {}, {}
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get('function'), dict):
            raise ValueError('Invalid observed BFCL tool declaration')
        f = tool['function']; name = f.get('name')
        if (not isinstance(name, str) or not name or name in descriptions or
                not isinstance(f.get('parameters'), dict) or
                not isinstance(f.get('description', ''), str)):
            raise ValueError('Invalid or duplicate observed BFCL function')
        descriptions[name] = f.get('description', '')
        parameters[name] = f['parameters']
    return {'policy': policy, 'tools': descriptions, 'tool_parameters': parameters}


def context_from_request(messages, policy):
    if (not isinstance(messages, list) or not messages or
            messages[0].get('role') != 'system' or
            not isinstance(messages[0].get('content'), str)):
        raise ValueError('Missing original BFCL system request')
    prefix = policy + ' Tool specifications:\n'
    text = messages[0]['content']
    if not text.startswith(prefix):
        raise ValueError('Observed BFCL request policy differs from the immutable static policy')
    tools, end = json.JSONDecoder().raw_decode(text[len(prefix):])
    tail = text[len(prefix):][end:]
    if tail and not tail.startswith('\n'):
        raise ValueError('Malformed observed BFCL tool boundary')
    return static_context(tools, policy)


def recover(directory, policy):
    directory = Path(directory)
    partial = directory / 'partial-trajectory.json'
    header = directory / 'episode-interface.json'
    if partial.is_file():
        data = read_json(partial)
        messages = data.get('failed_request')
        context = context_from_request(messages, policy)
        if header.is_file():
            evidence = read_json(header)
            if (evidence.get('domain_context') != context or
                    evidence.get('system_message_sha256') != digest(messages[0])):
                raise ValueError('BFCL interface receipt disagrees with saved request')
        return {**context, 'interface_evidence': {
            'source': 'partial-trajectory.failed_request',
            'artifact_sha256': file_sha256(partial),
            'system_message_sha256': digest(messages[0]),
            'reconstructed_from_actual_input': True}}
    if header.is_file():
        evidence = read_json(header)
        context = context_from_request([evidence.get('system_message')], policy)
        if (evidence.get('domain_context') != context or
                evidence.get('system_message_sha256') != digest(evidence['system_message'])):
            raise ValueError('Invalid BFCL pre-generation interface receipt')
        return {**context, 'interface_evidence': {
            'source': 'pre-generation-interface', 'artifact_sha256': file_sha256(header)}}
    return None
