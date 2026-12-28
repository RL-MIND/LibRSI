"""Versioned ACE playbook. Entire payload is covered by artifact fingerprints."""
import copy
import re

SECTIONS = ('strategies_and_insights', 'formulas_and_calculations',
            'code_snippets_and_templates', 'common_mistakes_to_avoid',
            'problem_solving_heuristics', 'context_clues_and_indicators', 'others')
PREFIXES = ('strat', 'calc', 'code', 'err', 'prob', 'ctx', 'misc')


def empty_book():
    return {'version': 1, 'next_id': 1, 'bullets': []}


def validate_context(value):
    if not isinstance(value, dict) or set(value) != {'playbook', 'reflection'}:
        raise ValueError('ACE context requires playbook and reflection')
    if not isinstance(value['reflection'], str):
        raise ValueError('ACE reflection must be text')
    book = value['playbook']
    if (not isinstance(book, dict) or set(book) != {'version', 'next_id', 'bullets'}
            or type(book['version']) is not int or book['version'] != 1 or type(book['next_id']) is not int
            or book['next_id'] < 1 or not isinstance(book['bullets'], list)):
        raise ValueError('Invalid ACE playbook')
    seen = set()
    for b in book['bullets']:
        if not isinstance(b, dict) or set(b) != {'id', 'section', 'content', 'helpful', 'harmful'}:
            raise ValueError('Invalid ACE bullet fields')
        identity = b['id']
        match = re.fullmatch(r'[a-z]+-(\d{5,})', identity) if isinstance(identity, str) else None
        if (not match or identity in seen or int(match[1]) >= book['next_id']
                or b['section'] not in SECTIONS or not isinstance(b['content'], str)
                or not b['content'].strip()
                or any(type(b[k]) is not int or b[k] < 0 for k in ('helpful', 'harmful'))):
            raise ValueError('Invalid ACE bullet ID, section, content or counters')
        from harness.manager import FORBIDDEN_TOKENS
        if any(t.lower() in b['content'].lower() for t in FORBIDDEN_TOKENS):
            raise ValueError('Forbidden harness content in ACE bullet')
        seen.add(identity)
    return value


def render_book(book):
    validate_context({'playbook': book, 'reflection': ''})
    lines = []
    for section in SECTIONS:
        lines.append('## ' + section.upper().replace('_', ' '))
        lines.extend(f"[{b['id']}] helpful={b['helpful']} harmful={b['harmful']} :: {b['content']}"
                     for b in book['bullets'] if b['section'] == section)
    return '\n'.join(lines)


def render_context(value):
    validate_context(value)
    text = 'ACE PLAYBOOK (reusable guidance; follow the task/tool output contract):\n' + render_book(value['playbook'])
    if value['reflection']:
        text += '\nFeedback from the previous Improve attempt:\n' + value['reflection']
    return text


def tag_bullets(book, tags, cited):
    result = copy.deepcopy(book)
    by_id = {b['id']: b for b in result['bullets']}
    seen = set()
    if not isinstance(tags, list):
        raise ValueError('bullet_tags must be a list')
    for tag in tags:
        if (not isinstance(tag, dict) or set(tag) != {'id', 'tag'} or tag['id'] not in by_id
                or tag['id'] not in cited or tag['id'] in seen
                or tag['tag'] not in ('helpful', 'harmful', 'neutral')):
            raise ValueError('Invalid or uncited ACE bullet tag')
        seen.add(tag['id'])
        if tag['tag'] != 'neutral':
            by_id[tag['id']][tag['tag']] += 1
    return result


def apply_additions(book, operations):
    """Atomic ADD-only deltas, matching the supplied ACE implementation."""
    result = copy.deepcopy(book)
    if not isinstance(operations, list):
        raise ValueError('operations must be a list')
    contents = {b['content'].strip() for b in result['bullets']}
    for op in operations:
        if (not isinstance(op, dict) or set(op) != {'type', 'section', 'content'}
                or op['type'] != 'ADD' or not isinstance(op['section'], str)
                or not isinstance(op['content'], str) or not op['content'].strip()):
            raise ValueError('ACE curator supports ADD operations only')
        section = op['section'].lower().replace(' & ', '_and_').replace(' ', '_')
        if section == 'financial_strategies_and_insights':
            section = 'strategies_and_insights'
        if section not in SECTIONS:
            section = 'others'
        content = op['content'].strip()
        if content in contents:
            continue
        identity = PREFIXES[SECTIONS.index(section)] + f"-{result['next_id']:05d}"
        result['next_id'] += 1
        result['bullets'].append(dict(id=identity, section=section, content=content, helpful=0, harmful=0))
        contents.add(content)
    validate_context({'playbook': result, 'reflection': ''})
    return result
