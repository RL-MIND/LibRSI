"""Conservative exact long-cycle detection; never a task verdict."""
import json
import re
from collections import Counter

VERSION = 'json-string-repetition-recovery-v1'


class RepetitiveGeneration(Exception):
    def __init__(self, signal):
        super().__init__('Unsent draft contains a confirmed long repeated cycle')
        self.signal = signal


def duplicate_object_keys(text):
    """Count duplicates within each object, not across objects in an array."""
    stack = []
    duplicates = 0
    decoder = json.JSONDecoder()
    i = 0
    while i < len(text):
        char = text[i]
        if char == '"':
            try:
                value, end = decoder.raw_decode(text, i)
            except ValueError:
                break  # Partial final string is not evidence.
            after = end
            while after < len(text) and text[after].isspace():
                after += 1
            if stack and isinstance(stack[-1], set) and after < len(text) and text[after] == ':':
                duplicates += value in stack[-1]
                stack[-1].add(value)
            i = end
            continue
        if char == '{': stack.append(set())
        elif char == '[': stack.append(None)
        elif char in '}]' and stack: stack.pop()
        i += 1
    return duplicates



# Only unfinished top-level explanatory prose is eligible. Nested values,
# tool arguments, arrays, code, and completed strings retain their semantics.
EXPLANATORY_FIELDS = frozenset({'hypothesis', 'rationale', 'reasoning', 'explanation', 'analysis'})


def unfinished_prose(raw):
    # Permit unescaped quotation marks in malformed explanatory prose, but
    # never cross an unescaped JSON field/value boundary or nested key.
    escaped = []
    i = 0
    while i < len(raw):
        char = raw[i]
        if char == chr(92):
            if i + 1 == len(raw): return None
            escaped.append(raw[i:i + 2]); i += 2; continue
        if char == '"':
            rest = raw[i + 1:].lstrip()
            if not rest or rest[0] in ',}:]': return None
            escaped.append(chr(92) + '"')
        else: escaped.append(char)
        i += 1
    try: return json.loads('"' + ''.join(escaped) + '"')
    except ValueError: return None


def open_explanatory_string(text):
    decoder = json.JSONDecoder()
    if not text.lstrip().startswith('{'): return None
    i = text.index('{') + 1
    while i < len(text):
        while i < len(text) and text[i].isspace(): i += 1
        try: key, i = decoder.raw_decode(text, i)
        except ValueError: return None
        if not isinstance(key, str): return None
        while i < len(text) and text[i].isspace(): i += 1
        if i >= len(text) or text[i] != ':': return None
        i += 1
        while i < len(text) and text[i].isspace(): i += 1
        start = i
        try: _, i = decoder.raw_decode(text, i)
        except ValueError: i = start
        if i != start:
            while i < len(text) and text[i].isspace(): i += 1
            if i >= len(text) or text[i] == '}': return None
            if text[i] == ',':
                i += 1
                continue
        if key not in EXPLANATORY_FIELDS or text[start:start + 1] != '"': return None
        value = unfinished_prose(text[start + 1:])
        return (key, value) if value is not None else None
    return None


def variable_string_repetition(text):
    current = open_explanatory_string(text)
    if current is None: return None
    key, value = current
    if len(value) < 20000 or '\n' in value or '```' in value:
        return None
    # Sentence order and transition wording may change. Require several long
    # verbatim sentences to dominate two recent disjoint windows. No fuzzy
    # semantic model, benchmark IDs, tool names, or grade-dependent rules.
    tail = value[-32768:]
    pieces = re.split(r'(?<=[.!?。！？])\s+', tail)
    sentences = pieces[1:-1]  # Boundary fragments cannot support a signal.
    counts = Counter(sentences)
    repeated = {s for s, n in counts.items() if n >= 6 and len(s) >= 80}
    if len(repeated) < 3: return None
    coverages = []
    for window in (tail[-16384:-8192], tail[-8192:]):
        whole = re.split(r'(?<=[.!?。！？])\s+', window)[1:-1]
        covered = sum(len(s) for s in whole if s in repeated)
        coverages.append(covered / len(window))
    if min(coverages) < .75: return None
    return {'version': VERSION, 'kind': 'variable_repetition_in_json_string',
            'field': key, 'verified_chars': 16384,
            'distinct_repeated_sentences': len(repeated),
            'minimum_sentence_occurrences': min(counts[s] for s in repeated),
            'recent_window_coverage': coverages}


def detect(text, *, tool_calls=False):
    # Four exact cycles, at least 16 KiB, and a bounded search. No task IDs,
    # benchmark data, grades, or tool names are used.
    if tool_calls or not isinstance(text, str) or len(text) < 16384:
        return None
    # Malformed/unfinished JSON prose can evade the field parser. Accept only
    # an exact long prose cycle, never repeated object/array schemas or code.
    if '```' not in text[-16384:]:
        try:
            json.loads(text)
        except ValueError:
            tail = text[-65536:]
            anchor = tail[-128:]
            end = len(tail) - 128
            candidate = tail.rfind(anchor, max(0, end - 8192), end)
            while candidate >= 0:
                period = end - candidate
                width = max(16384, period * 8)
                cycle = tail[-period:]
                if (129 <= period <= 1024 and width <= len(tail)
                        and not any(c in cycle for c in '{}[]')
                        and len(re.findall(r'[A-Za-z]{3,}', cycle)) >= 12
                        and len({s.strip() for s in re.findall(r'[^.!?。！？]{20,}[.!?。！？]',
                                 cycle.replace('\\n', ' ').replace('\\r', ' '))}) >= 3
                        and sum(cycle.count(c) for c in '.!?。！？') >= 2):
                    sample = tail[-width:]
                    if sample[period:] == sample[:-period]:
                        return {'version': VERSION, 'kind': 'unfinished_prose_exact_cycle',
                                'period_chars': period, 'verified_chars': width,
                                'minimum_complete_cycles': width // period}
                candidate = tail.rfind(anchor, max(0, end - 8192), candidate)
    from modeling.reliability_protocol import extra_repetition
    extra = extra_repetition(text)
    if extra is not None:
        return extra
    structured = text.lstrip().startswith(('{', '['))
    if structured:
        signal = variable_string_repetition(text)
        if signal is not None:
            return signal
        # Repeated array elements / object schemas can be intentional. Only
        # duplicated keys in the SAME object qualify as structured degeneration.
        duplicates = duplicate_object_keys(text)
        if duplicates < 4:
            return None
    elif '```' in text:
        return None
    tail = text[-65536:]
    anchor = tail[-128:]
    end = len(tail) - 128
    candidate = tail.rfind(anchor, max(0, end - 8192), end)
    while candidate >= 0:
        period = end - candidate
        width = max(16384, period * 4)
        if period >= 129 and width <= len(tail):
            sample = tail[-width:]
            if sample[period:] == sample[:-period]:
                return {'version': VERSION, 'kind': 'exact_long_cycle',
                        'period_chars': period, 'verified_chars': width,
                        'minimum_complete_cycles': width // period,
                        'duplicate_object_keys': duplicates if structured else None}
        candidate = tail.rfind(anchor, max(0, end - 8192), candidate)
    return None
