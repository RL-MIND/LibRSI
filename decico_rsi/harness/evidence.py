"""Exact visible evidence, with explicit policy/tool/schema source types."""
import json


def _nodes(value):
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from _nodes(child)


def supports(ref, context):
    quote = ref.get('quote')
    if not isinstance(quote, str) or not quote.strip():
        return False
    kind = ref.get('source')
    if kind == 'policy':
        candidates = [context.get('policy', '')]
    elif kind in ('tool_description', 'tool_parameter'):
        tool = ref.get('tool')
        if not isinstance(tool, str):
            return False
        if kind == 'tool_description':
            candidates = [context.get('tools', {}).get(tool, '')]
        else:
            value = context.get('tool_parameters', {}).get(tool)
            if value is None:
                return False  # Conflicting same-name schemas cannot be guessed.
            path = ref.get('path', [])
            if not isinstance(path, list) or any(not isinstance(x, str) for x in path):
                return False
            for key in path:
                if not isinstance(value, dict) or key not in value:
                    return False
                value = value[key]
            candidates = list(_nodes(value))
    elif kind is None:
        # Backward-compatible reviewer shape, still restricted to visible data.
        candidates = [context.get('policy', ''), *context.get('tools', {}).values()]
        candidates += list(_nodes(context.get('tool_parameters', {})))
    else:
        return False
    if any(isinstance(value, str) and quote in value for value in candidates):
        return True
    # JSON object quotations may change whitespace/key order, never values.
    try:
        parsed = json.loads(quote)
    except (ValueError, TypeError):
        return False
    return isinstance(parsed, (dict, list)) and any(parsed == value for value in candidates)
