"""Bounded recovery for adjacent, unchanged, successful read-only tool queries.

Uses visible executed calls/results only. No task IDs, labels, scores, references,
split names, future turns or simulator private state enter the detector.
"""
import copy
import json
from common import digest

VERSION = 'readonly-tool-loop-recovery-v1'
MAX_REPAIRS = 2
# Explicitly reviewed deterministic getters, not a name-prefix heuristic.
# Unknown tools, writes, mixed batches and error results reset the detector.
READ_ONLY = frozenset({('TradingBot', name) for name in (
    'get_stock_info', 'get_symbol_by_name', 'get_watchlist',
    'get_order_history', 'get_order_details', 'get_available_stocks')})
GUIDANCE = (
    '\n\n<tool_loop_recovery>\n'
    'Your unsent draft repeats a successful read-only query from the immediately '
    'preceding step in this same user turn. No other tool action or user message '
    'has intervened. Its full result is already in the conversation. Use that '
    'observation to choose your next response or action; do not assume the task '
    'is complete and do not invent missing information. If the user request '
    'actually requires repeating this query (for example an explicit refresh '
    'or repeated measurement), you may confirm it with exactly this JSON object: '
    '{"repeat_query_reason":"explain the need using visible conversation only",'
    '"calls":[{"name":"tool_name","arguments":{}}]}. '
    'Otherwise use the original response format. No tool has been executed '
    'for the rejected draft. All original policies remain in force.\n'
    '</tool_loop_recovery>')


def repair_messages(messages):
    out = copy.deepcopy(messages)
    assert out and out[0]['role'] == 'system'
    out[0]['content'] += GUIDANCE
    return out


def confirmed_message(raw, decode):
    """Explicit intent escape hatch, accepted only inside a triggered repair."""
    content = raw.get('content')
    try: obj = json.loads(content) if isinstance(content, str) else None
    except ValueError: obj = None
    if isinstance(obj, dict) and set(obj) == {'repeat_query_reason', 'calls'}:
        reason = obj['repeat_query_reason']
        if not isinstance(reason, str) or not 8 <= len(reason.strip()) <= 1000:
            raise ValueError('A repeated query requires an explicit bounded reason')
        if not isinstance(obj['calls'], list) or len(obj['calls']) != 1:
            raise ValueError('Repeat confirmation requires exactly one call')
        message = {'role':'assistant', 'content':json.dumps(obj['calls'], ensure_ascii=False, sort_keys=True)}
        decode(message)
        return message, reason.strip()
    return copy.deepcopy(raw), None


class Detector:
    def __init__(self, methods):
        self.methods = methods
        self.previous = None
        self.confirmed = set()

    def new_turn(self):
        self.previous = None
        self.confirmed.clear()

    def key(self, calls):
        if len(calls) != 1: return None
        call = calls[0]; method = self.methods.get(call.get('name'))
        owner = type(getattr(method, '__self__', None)).__name__
        if (owner, call.get('name')) not in READ_ONLY: return None
        return digest(call)

    def signal(self, calls):
        key = self.key(calls)
        if key and self.previous and self.previous['call_sha256'] == key and key not in self.confirmed:
            return {'version':VERSION, **self.previous}
        return None

    def confirm(self, calls):
        key = self.key(calls)
        if key: self.confirmed.add(key)

    def observe(self, calls, outputs):
        self.previous = None
        key = self.key(calls)
        if not key or len(outputs) != 1: return
        try: value = json.loads(outputs[0])
        except (ValueError, TypeError): return
        if not isinstance(value, dict) or 'error' in value: return
        self.previous = {'call_sha256':key, 'output_sha256':digest(outputs[0])}


def verify_record(record, messages, calls, detector, decode, final_message):
    """Replay control decisions without re-generating or executing rejected drafts."""
    if record.get('version') != VERSION or not 1 <= len(record.get('drafts', [])) <= MAX_REPAIRS:
        raise ValueError('Invalid tool loop recovery version or repair count')
    if record['messages'] != repair_messages(messages):
        raise ValueError('Tool loop recovery changed the original history')
    for draft in record['drafts']:
        if detector.signal(decode(draft['response'])) != record['signal']:
            raise ValueError('Unjustified tool loop recovery')
    effective, reason = confirmed_message(record['final_response'], decode)
    if effective != final_message or reason != record.get('confirmed_repeat_reason'):
        raise ValueError('Tool loop recovery final response changed')
    if reason:
        if detector.key(calls) != record['signal']['call_sha256']:
            raise ValueError('Repeat confirmation does not match the rejected query')
        detector.confirm(calls)
    elif detector.signal(calls):
        raise ValueError('Unrecovered duplicate query')
