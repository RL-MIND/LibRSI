"""Adapt recorded API messages to tokenizer chat-template inputs."""
import json
from copy import deepcopy


ENCODING_VERSION = 'tool-arguments-object-nonthinking-v2'
CHAT_TEMPLATE_KWARGS = {'enable_thinking': False}


def normalize_template_messages(messages):
    """Decode tool arguments without mutating the recorded sample or its hash."""
    normalized = deepcopy(messages)
    for message_index, message in enumerate(normalized):
        calls = message.get('tool_calls')
        if calls is None:
            continue
        if not isinstance(calls, list):
            raise ValueError(f'message[{message_index}].tool_calls must be a list')
        for call_index, call in enumerate(calls):
            location = f'message[{message_index}].tool_calls[{call_index}]'
            if not isinstance(call, dict):
                raise ValueError(f'{location} must be an object')
            function = call.get('function', call)
            if not isinstance(function, dict):
                raise ValueError(f'{location}.function must be an object')
            if 'arguments' not in function:
                continue
            arguments = function['arguments']
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{location}.arguments contains invalid JSON') from exc
            if not isinstance(arguments, dict):
                raise ValueError(f'{location}.arguments must be a JSON object; '
                                 f'got {type(arguments).__name__}')
            function['arguments'] = arguments
    return normalized
