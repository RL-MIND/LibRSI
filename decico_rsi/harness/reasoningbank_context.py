"""Frozen, query-conditioned ReasoningBank memory. No network/model imports.

BM25 replaces upstream auxiliary embeddings for the student-only protocol.
Retrieval is read-only on every partition, including held-out evaluation.
"""
from collections import Counter
import copy
import hashlib
import json
import math
import re

VERSION = 'reasoningbank-bfcl-v1'
FIELDS = {'version', 'retrieval', 'top_k', 'max_context_chars', 'experiences'}
ITEM_FIELDS = {'title', 'description', 'content'}


def identity(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def query_text(row):
    # Never include expected calls, state, task ID, score, or split metadata.
    return json.dumps(row['messages'], ensure_ascii=False, sort_keys=True)


def empty_bank(top_k=1, max_context_chars=12000):
    return dict(version=VERSION, retrieval='bm25', top_k=top_k,
                max_context_chars=max_context_chars, experiences=[])


def validate_items(items, maximum=3):
    if not isinstance(items, list) or not 1 <= len(items) <= maximum:
        raise ValueError('ReasoningBank needs 1..%d memory items' % maximum)
    seen = set()
    for item in items:
        if not isinstance(item, dict) or set(item) != ITEM_FIELDS:
            raise ValueError('Memory requires title, description and content')
        for key, limit in [('title', 200), ('description', 600), ('content', 2400)]:
            text = item[key]
            if not isinstance(text, str) or not text.strip() or len(text) > limit:
                raise ValueError('Invalid ReasoningBank ' + key)
            if any(s in text.lower() for s in ('###stop###', 'evaluation_criteria', 'reward_basis')):
                raise ValueError('Forbidden memory content')
        key = identity(item)
        if key in seen:
            raise ValueError('Duplicate memory item')
        seen.add(key)
    return items


def validate_context(bank):
    if not isinstance(bank, dict) or set(bank) != FIELDS:
        raise ValueError('Invalid ReasoningBank context fields')
    if bank['version'] != VERSION or bank['retrieval'] != 'bm25':
        raise ValueError('Unsupported ReasoningBank version/retrieval')
    if type(bank['top_k']) is not int or not 1 <= bank['top_k'] <= 10:
        raise ValueError('ReasoningBank top_k must be 1..10')
    if type(bank['max_context_chars']) is not int or not 500 <= bank['max_context_chars'] <= 40000:
        raise ValueError('Invalid ReasoningBank context budget')
    if not isinstance(bank['experiences'], list) or len(bank['experiences']) > 2048:
        raise ValueError('Invalid ReasoningBank experiences')
    ids = set()
    for exp in bank['experiences']:
        if not isinstance(exp, dict) or set(exp) != {'id', 'query', 'items', 'source'}:
            raise ValueError('Invalid ReasoningBank experience')
        if not isinstance(exp['query'], str) or not exp['query'] or len(exp['query']) > 100000:
            raise ValueError('Invalid ReasoningBank source query')
        validate_items(exp['items'])
        source = exp['source']
        if (not isinstance(source, dict) or set(source) != {'task_id', 'trajectory_sha256', 'self_judgment'}
                or not isinstance(source['task_id'], str)
                or not isinstance(source['trajectory_sha256'], str)
                or re.fullmatch('[a-f0-9]{64}', source['trajectory_sha256']) is None
                or source['self_judgment'] not in ('success', 'failure')):
            raise ValueError('Invalid ReasoningBank provenance')
        if exp['id'] != identity({k: v for k, v in exp.items() if k != 'id'}) or exp['id'] in ids:
            raise ValueError('ReasoningBank identity mismatch or duplicate')
        ids.add(exp['id'])
    return bank


def add_experience(bank, query, items, source):
    validate_context(bank)
    validate_items(items)
    value = dict(query=query, items=copy.deepcopy(items), source=copy.deepcopy(source))
    value['id'] = identity(value)
    result = copy.deepcopy(bank)
    if value['id'] not in {e['id'] for e in result['experiences']}:
        result['experiences'].append(value)
    return validate_context(result)


def _tokens(text):
    # Split camel/snake identifiers and retain individual CJK characters.
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text).replace('_', ' ').lower()
    return re.findall(r'[a-z0-9]+|[\u3400-\u9fff]', text)


def retrieve(bank, query):
    validate_context(bank)
    experiences = bank['experiences']
    if not experiences:
        return []
    documents = [Counter(_tokens(e['query'])) for e in experiences]
    lengths = [sum(d.values()) for d in documents]
    average = sum(lengths) / len(lengths) or 1
    terms = set(_tokens(query))
    frequency = Counter(term for d in documents for term in d)
    scored = []
    for exp, doc, length in zip(experiences, documents, lengths):
        score = 0.
        for term in terms:
            tf = doc[term]
            if tf:
                idf = math.log(1 + (len(documents) - frequency[term] + .5) / (frequency[term] + .5))
                score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * length / average))
        scored.append((-score, exp['id'], exp))
    return [e for _, _, e in sorted(scored)[:bank['top_k']]]


def render_context(bank, row):
    """Whole memory items only; never render source queries or source answers."""
    selected = retrieve(bank, query_text(row))
    if not selected:
        return ''
    header = ('ReasoningBank: reusable lessons from prior experiences. Apply only when relevant; '
              'the current task and tool definitions take precedence.\n')
    rendered = []
    for experience in selected:
        for item in experience['items']:
            text = '\nTitle: {title}\nDescription: {description}\nContent: {content}\n'.format(**item)
            if len(header) + sum(map(len, rendered)) + len(text) <= bank['max_context_chars']:
                rendered.append(text)
    return header + ''.join(rendered) if rendered else ''
