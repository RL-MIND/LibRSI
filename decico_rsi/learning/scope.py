"""Immutable experiment domain scope, independent of mutable RSI policies."""
from pathlib import Path
from collections import Counter

from common import read_json, read_jsonl, file_sha256, write_json, write_jsonl

ROLES = ('improve', 'selection', 'audit', 'sealed_test')


def assert_domains(rows, config):
    allowed = config.get('domains')
    if allowed is None:  # Legacy isolated tests without an experiment config.
        return
    outside = sorted({row['domain'] for row in rows} - set(allowed))
    if outside:
        raise ValueError(f'Experiment domain scope violation: {outside}; allowed={allowed}')
    categories = config.get('bfcl_only', {}).get('categories')
    if categories is not None:
        outside = sorted({str(row.get('category')) for row in rows
                          if row['domain'] == 'bfcl' and row.get('category') not in categories})
        if outside:
            raise ValueError(f'BFCL category scope violation: {outside}; allowed={categories}')


def load_partition(config):
    root = Path(config['data'])
    manifest = read_json(root / 'manifest.json')
    if set(manifest['domains']) != set(config['domains']):
        raise ValueError('Config and immutable partition domains disagree')
    result, seen, group_roles = {}, set(), {}
    roles = ROLES + (('meta_eval',) if 'meta_eval.jsonl' in manifest['sha256'] else ())
    for role in roles:
        name = role + '.jsonl'
        if file_sha256(root / name) != manifest['sha256'][name]:
            raise ValueError(f'Partition content changed: {name}')
        rows = read_jsonl(root / name)
        if not rows:
            raise ValueError(f'Empty experiment partition: {role}')
        assert_domains(rows, config)
        for row in rows:
            key = (row['domain'], str(row['task_id']))
            if key in seen:
                raise ValueError(f'Task crosses partition roles or is duplicated: {key}')
            if role != 'sealed_test' and row.get('split_role') != role:
                raise ValueError(f'Wrong split_role in {role}: {key}')
            seen.add(key)
            if row.get('split_group'):
                group = row['split_group']
                if group in group_roles and group_roles[group] != role:
                    raise ValueError('Related task group crosses partition roles')
                group_roles[group] = role
        result[role] = rows
    return result


def restrict_partition(source, destination, domains):
    """Filter only by domain, preserving every row and its original role/order."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError('Derived partition is start-once; use a new directory')
    original = read_json(source / 'manifest.json')
    if not set(domains) <= set(original['domains']) or not domains:
        raise ValueError('Invalid derived domain scope')
    parts = load_partition({'data': str(source), 'domains': original['domains']})
    filtered = {role: [row for row in rows if row['domain'] in domains]
                for role, rows in parts.items()}
    if any(not rows for rows in filtered.values()):
        raise ValueError('Derived scope leaves an empty partition')
    destination.mkdir(parents=True)
    for role, rows in filtered.items():
        write_jsonl(destination / (role + '.jsonl'), rows)
    manifest = {'version': 'airline-retail-v1', 'seed': original.get('seed'),
        'domains': list(domains), 'counts': {k: len(v) for k, v in filtered.items()},
        'domain_counts': {k: dict(Counter(r['domain'] for r in v)) for k, v in filtered.items()},
        'source_partition': str(source.resolve()),
        'source_manifest_sha256': file_sha256(source / 'manifest.json'),
        'source_sha256': original['sha256'],
        'selection_rule': 'Domain membership only; preserve original rows, roles and order. No outcome filtering.',
        'imported_training_artifacts': [],
        'sha256': {role + '.jsonl': file_sha256(destination / (role + '.jsonl')) for role in filtered}}
    write_json(destination / 'manifest.json', manifest)
    load_partition({'data': str(destination), 'domains': domains})
    return manifest
