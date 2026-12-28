"""Bounded repair of a completed, repetitive draft before any environment action.

No score, task identity, split, reference answer or audit observation is consulted.
The transport must finish normally before repair; ambiguous streams never retry.
"""
from collections import Counter
from copy import deepcopy
import re

VERSION = 'same-turn-repetition-recovery-v1'
MAX_REPAIRS = 2
GUIDANCE = (
    '\n\n<generation_repair>\nThe previous unsent draft repeated itself. '
    'Using only the existing conversation and tool observations, produce one '
    'concise next response or valid next tool call. Do not repeat analysis, '
    'speculate about hidden state, invent facts, or repeat a failed action '
    'without new evidence. All original policies and user confirmations still '
    'apply.\n</generation_repair>')


def repetition(message):
    """Require substantial repeated prose; never inspect/repair tool arguments."""
    if not isinstance(message, dict) or message.get('tool_calls'):
        return None
    content = message.get('content')
    if not isinstance(content, str) or len(content) < 1024:
        return None
    # Structured responses and literal/code blocks may intentionally repeat.
    if content.lstrip().startswith(('{', '[')) or '```' in content:
        return None
    tail = content[-12000:]
    paragraphs = [' '.join(p.split()) for p in re.split(r'\n\s*\n', tail)]
    counts = Counter(p for p in paragraphs if len(p) >= 80)
    repeated = [(p, n) for p, n in counts.items() if n >= 3]
    repeated_chars = sum(len(p) * n for p, n in repeated)
    if repeated_chars >= 1024 and repeated_chars >= .5 * len(tail):
        return {'kind': 'repeated_paragraphs', 'repeated_chars': repeated_chars,
                'tail_chars': len(tail), 'max_repeats': max(n for _, n in repeated)}
    # Also detect continuous short cycles without paragraph boundaries.
    flat = ' '.join(tail.split())
    for period in range(1, min(2048, len(flat) // 3) + 1):
        width = max(1024, period * 3)
        if width <= len(flat):
            end = flat[-width:]
            if end[period:] == end[:-period]:
                return {'kind': 'periodic_tail', 'period_chars': period, 'tail_chars': width}
    return None


def repair_payload(original, attempt, structured=False):
    assert 1 <= attempt <= MAX_REPAIRS
    payload = deepcopy(original)
    messages = payload['messages']
    if messages[0].get('role') == 'system':
        from modeling.reliability_protocol import current as reliability
        guidance = GUIDANCE if reliability() is None else GUIDANCE.replace(
            'The previous unsent draft repeated itself.', 'The previous unsent draft failed to complete reliably.')
        from modeling.structured_recovery import guidance as structured_guidance
        if structured:
            guidance += structured_guidance(original)
        messages[0]['content'] += guidance
    else:
        messages.insert(0, {'role': 'system', 'content': GUIDANCE.strip()})
    # Only corrective drafts change decoding; the initial request is untouched.
    payload['repetition_penalty'] = 1.1 if attempt == 1 else 1.2
    return payload


def aggregate_usage(current, rejected):
    result = dict(current)
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        values = [current.get(key), *[x['usage'].get(key) for x in rejected]]
        result[key] = sum(values) if all(type(v) is int for v in values) else None
        if result[key] is None:
            from modeling.reliability_protocol import current as reliability
            if reliability():
                # Preserve unknown costs as unknown in raw per-attempt receipts.
                # Numeric episode counters are explicitly labelled lower bounds.
                result[key] = sum(v for v in values if type(v) is int)
                accounting = result.setdefault('usage_accounting', {
                    'complete': False, 'values_are_lower_bounds': True,
                    'reason': 'cancelled_draft_usage_unknown', 'known_tokens': {}})
                accounting['known_tokens'][key] = result[key]
    result['generation_recovery'] = {'version': VERSION, 'discarded_drafts': rejected,
                                    'current_attempt_usage': current}
    return result


class CompletionUsage:
    """Known completion-token lower bound, retaining missing usage explicitly.

    Cancelled streamed drafts have no final usage. An aggregate containing one
    therefore has a null total, but its other attempts still have known costs.
    This accounting must not prevent grading a successfully returned response.
    """
    def __init__(self):
        self.known = 0
        self.unknown_calls = 0

    def add(self, usage):
        usage = usage or {}
        recovery = usage.get('generation_recovery')
        if recovery:
            self.add(recovery.get('current_attempt_usage'))
            for draft in recovery.get('discarded_drafts', []):
                self.add(draft.get('usage'))
            return
        count = usage.get('completion_tokens')
        if type(count) is int and count >= 0:
            self.known += count
        else:
            self.unknown_calls += 1

    def summary(self):
        return {'output_tokens': self.known,
                'output_tokens_complete': self.unknown_calls == 0,
                'unknown_output_usage_calls': self.unknown_calls}
