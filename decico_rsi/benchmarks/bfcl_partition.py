"""Outcome-blind, category-stratified allocation of indivisible BFCL groups."""
from collections import Counter, defaultdict
from pathlib import Path
import copy
import json
import random
from common import digest, file_sha256, read_json, write_json, write_jsonl
from benchmarks.formats import import_source

STATIC_CATEGORIES = ('simple_python', 'multiple', 'parallel', 'parallel_multiple')
from benchmarks.bfcl_multiturn import CATEGORIES as MULTITURN_CATEGORIES
CATEGORIES = STATIC_CATEGORIES + MULTITURN_CATEGORIES
ROLES = ('improve', 'selection', 'meta_eval', 'audit', 'sealed_test')


def grouped(rows):
    parents = list(range(len(rows)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    owners = {}
    for i, row in enumerate(rows):
        if row['domain'] != 'bfcl' or row['category'] not in CATEGORIES:
            raise ValueError('Only the eight supported BFCL categories are allowed')
        keys = [('prompt', row['prompt_identity']), ('content', row['content_identity'])]
        if row.get('explicit_group') is not None:
            keys.append(('explicit', str(row['explicit_group'])))
        for key in keys:
            if key in owners:
                parents[find(i)] = find(owners[key])
            owners[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    return {digest(sorted({r['prompt_identity'] for r in members})): members
            for members in groups.values()}


def split(rows, minimums, seed):
    if set(minimums) != set(ROLES) or any(type(n) is not int or n < 2 for n in minimums.values()):
        raise ValueError('Positive independent-group floors required for all five roles')
    categories = tuple(c for c in CATEGORIES if any(r['category']==c for r in rows))
    groups = grouped(rows)
    cats = {g: {r['category'] for r in members} for g, members in groups.items()}
    totals = Counter(c for cs in cats.values() for c in cs)
    if any(totals[c] < sum(minimums.values()) for c in categories):
        raise ValueError('Insufficient independent groups for requested category floors: ' + str(dict(totals)))
    # Multi-label groups stay intact. Retry deterministic tie orders, never inspect
    # answers/outcomes and never lower a coverage floor to make allocation pass.
    for attempt in range(128):
        rng = random.Random(seed + attempt)
        remaining = set(groups)
        counts = {r: Counter() for r in ROLES}
        assignment = {}
        pending = [r for r in ROLES if r != 'improve']
        success = True
        while any(counts[r][c] < minimums[r] for r in pending for c in categories):
            demands = [(minimums[r] - counts[r][c], r, c) for r in pending for c in categories
                       if counts[r][c] < minimums[r]]
            _, role, category = max(demands)
            available = Counter(c for g in remaining for c in cats[g])
            candidates = []
            for g in sorted(remaining):
                if category not in cats[g]:
                    continue
                # Reserve improve and every other held-out role's group floor.
                if any(available[c] - 1 < minimums['improve'] + sum(
                    max(0, minimums[r] - counts[r][c]) for r in pending if r != role)
                    + max(0, minimums[role] - counts[role][c] - 1) for c in cats[g]):
                    continue
                overflow = sum(counts[role][c] >= minimums[role] for c in cats[g])
                benefit = sum(counts[role][c] < minimums[role] for c in cats[g])
                candidates.append((overflow, -benefit, len(groups[g]), rng.random(), g))
            if not candidates:
                success = False
                break
            g = min(candidates)[-1]
            assignment[g] = role
            remaining.remove(g)
            counts[role].update(cats[g])
        if not success:
            continue
        for g in remaining:
            assignment[g] = 'improve'
            counts['improve'].update(cats[g])
        if any(counts[r][c] < minimums[r] for r in ROLES for c in categories):
            continue
        parts = {r: [] for r in ROLES}
        for g, members in sorted(groups.items()):
            role = assignment[g]
            parts[role].extend({**r, 'split_group': g, 'split_role': role} for r in members)
        for role in parts:
            parts[role].sort(key=lambda r: (r['category'], r['task_id']))
        return parts
    raise ValueError('Could not allocate intact groups; supply more data, never relax floors silently')


def build(directory, spec, config, *, base_dir=None):
    directory = Path(directory)
    if directory.exists():
        raise ValueError('BFCL partition is start-once')
    spec = copy.deepcopy(spec)
    rows, input_hashes, seen = [], {}, {}
    if [s['name'] for s in spec['sources']] != ['bfcl']:
        raise ValueError('BFCL-only dataset source required')
    for entry in spec['sources'][0]['files']:
        for key in ('path', 'answer_path'):
            if key in entry and not Path(entry[key]).is_absolute():
                entry[key] = str(Path(base_dir or '.').resolve() / entry[key])
    imported, input_hashes = import_source(spec['sources'][0])
    if set(r['category'] for r in imported) != set(config['bfcl_only']['categories']):
        raise ValueError('Dataset categories differ from the sealed experiment profile')
    for row in imported:
        identity = row['content_identity']
        if identity in seen:
            old = seen[identity]
            if (old['expected_calls'], old['answer_kind']) != (row['expected_calls'], row['answer_kind']):
                raise ValueError('Conflicting duplicate answer labels')
            continue
        seen[identity] = row
        rows.append(row)
    parts = split(rows, spec['role_minimum_groups_per_category'], config['seed'])
    directory.mkdir(parents=True)
    for role, members in parts.items():
        # Exact partition bytes must match on Windows and Linux.
        with (directory / (role + '.jsonl')).open('w', encoding='utf-8', newline='\n') as target:
            for row in members:
                target.write(json.dumps(row, ensure_ascii=False) + '\n')
    counts = {role: dict(Counter(r['category'] for r in members)) for role, members in parts.items()}
    group_counts = {role: {c: len({r['split_group'] for r in members if r['category'] == c})
                          for c in config['bfcl_only']['categories']} for role, members in parts.items()}
    manifest = {'version': 'bfcl-category-group-v1', 'seed': config['seed'], 'domains': ['bfcl'],
        'counts': {r: len(v) for r, v in parts.items()}, 'category_counts': counts,
        'category_group_counts': group_counts, 'minimum_groups_per_category': spec['role_minimum_groups_per_category'],
        'local_input_sha256': input_hashes,
        'explicit_exclusions': {uid:reason for e in spec['sources'][0]['files'] for uid,reason in e.get('excluded_ids',{}).items()}, 'duplicates_removed': len(imported) - len(rows),
        'group_rule': 'transitive normalized prompt/content/explicit group; no semantic-paraphrase independence claim',
        'allocation_uses_outcomes_or_answers': False, 'imported_training_artifacts': [],
        'historical_exposure': spec.get('provenance_note'),
        'sha256': {r + '.jsonl': file_sha256(directory / (r + '.jsonl')) for r in ROLES}}
    write_json(directory / 'manifest.json', manifest)
    return manifest
