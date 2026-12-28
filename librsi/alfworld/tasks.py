"""Outcome-blind, game-group-disjoint ALFWorld partitions; no LLM imports."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import random

from . import VERSION
from .io import contained, digest, read, sha256, write

TASK_TYPES = ('pick_and_place_simple', 'look_at_obj_in_light',
              'pick_clean_then_place_in_recep', 'pick_heat_then_place_in_recep',
              'pick_cool_then_place_in_recep', 'pick_two_obj_and_place')
ROLES = ('improve', 'selection', 'audit', 'sealed_test')
PARTITION_POLICY = 'official-train-group-selection_seen-audit_unseen-sealed-v2'
LEGACY_POLICY = 'official-train-group-holdouts_seen-audit_unseen-sealed-v1'
LEGACY_ROLES = ('improve', 'selection', 'meta_eval', 'audit', 'sealed_test')


def scan(data_root):
    root = Path(data_root).resolve()
    # Accept either ALFWORLD_DATA or its json_2.1.1 directory.
    prefix = 'json_2.1.1' if (root / 'json_2.1.1').is_dir() else ''
    rows, excluded = [], []
    for split in ('train', 'valid_seen', 'valid_unseen'):
        directory = root / prefix / split
        if not directory.is_dir():
            raise ValueError('Missing original split: ' + str(directory))
        for metadata in sorted(directory.rglob('traj_data.json')):
            folder = metadata.parent
            rel = folder.relative_to(root).as_posix()
            game = folder / 'game.tw-pddl'
            info = read(metadata)
            reason = None
            if 'movable' in rel or 'Sliced' in rel:
                reason = 'unsupported_movable_or_sliced'
            elif info.get('task_type') not in TASK_TYPES:
                reason = 'unsupported_task_type'
            elif not game.is_file():
                reason = 'missing_game'
            else:
                doc = read(game)
                if doc.get('solvable') is not True:
                    reason = 'not_marked_solvable'
                elif not all(isinstance(doc.get(k), str) and doc[k] for k in
                             ('pddl_domain', 'pddl_problem', 'grammar')):
                    reason = 'invalid_game_payload'
            if reason:
                excluded.append({'path': rel, 'reason': reason})
                continue
            # Grammar / natural-language variants share a semantic game group.
            group = digest([doc['pddl_domain'], doc['pddl_problem']])
            rows.append({'domain': 'alfworld', 'benchmark': 'alfworld',
                         'task_id': 'alfworld-' + digest(rel)[:24],
                         'category': info['task_type'], 'original_split': split,
                         'split_group': group, 'game_path': game.relative_to(root).as_posix(),
                         'game_sha256': sha256(game), 'metadata_path': metadata.relative_to(root).as_posix(),
                         'metadata_sha256': sha256(metadata)})
    return rows, excluded


def build(data_root, output, *, seed=42, selection_per_type=30):
    output = Path(output)
    if output.exists():
        raise ValueError('Partition output must be new')
    if type(selection_per_type) is not int or selection_per_type < 1:
        raise ValueError('Holdout group counts must be positive integers')
    rows, excluded = scan(data_root)
    groups = defaultdict(list)
    for row in rows:
        groups[row['split_group']].append(row)
    for members in groups.values():
        if len({r['original_split'] for r in members}) != 1:
            raise ValueError('Semantic game group crosses official splits')
        if len({r['category'] for r in members}) != 1:
            raise ValueError('Semantic game group crosses task types')
    parts = {role: [] for role in ROLES}
    rng = random.Random(seed)
    for category in TASK_TYPES:
        keys = sorted(g for g, rs in groups.items()
                      if rs[0]['original_split'] == 'train' and rs[0]['category'] == category)
        if len(keys) < selection_per_type + 1:
            raise ValueError('Insufficient independent train games: ' + category)
        rng.shuffle(keys)
        for i, key in enumerate(keys):
            role = 'selection' if i < selection_per_type else 'improve'
            parts[role].extend({**r, 'split_role': role} for r in groups[key])
    for row in rows:
        if row['original_split'] != 'train':
            role = 'audit' if row['original_split'] == 'valid_seen' else 'sealed_test'
            parts[role].append({**row, 'split_role': role})
    if any(not part for part in parts.values()):
        raise ValueError('Every partition role must be nonempty')
    metadata = {'version': VERSION, 'seed': seed, 'domains': ['alfworld'],
                'source_root_at_preparation': str(Path(data_root).resolve()),
                'selection_groups_per_type': selection_per_type}
    return _write_partition(output, parts, excluded, metadata)


def _write_partition(output, parts, excluded, metadata):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for role, part in parts.items():
        part.sort(key=lambda r: r['task_id'])
        (output / (role + '.jsonl')).write_text(
            ''.join(json.dumps(r, sort_keys=True) + '\n' for r in part), encoding='utf-8', newline='\n')
    write(output / 'excluded.json', excluded)
    manifest = {**metadata, 'partition_policy': PARTITION_POLICY,
                'counts': {k: len(v) for k, v in parts.items()},
                'group_counts': {k: len({r['split_group'] for r in v}) for k, v in parts.items()},
                'category_counts': {k: dict(Counter(r['category'] for r in v)) for k, v in parts.items()},
                'sha256': {r + '.jsonl': sha256(output / (r + '.jsonl')) for r in ROLES},
                'excluded_sha256': sha256(output / 'excluded.json'), 'model_calls': 0}
    write(output / 'manifest.json', manifest)
    return manifest


def _read_partition(partition, *, legacy=False):
    root = Path(partition)
    manifest = read(root / 'manifest.json')
    policy = LEGACY_POLICY if legacy else PARTITION_POLICY
    roles = LEGACY_ROLES if legacy else ROLES
    if not legacy and manifest.get('partition_policy') == LEGACY_POLICY:
        raise ValueError('Legacy ALFWorld Selection/Meta-eval partition; run alfworld migrate-partition into a new directory')
    if manifest.get('version') != VERSION or manifest.get('partition_policy') != policy:
        raise ValueError('Unknown ALFWorld partition contract')
    if set(manifest.get('sha256', {})) != {r + '.jsonl' for r in roles}:
        raise ValueError('Partition roles differ from the declared protocol')
    if not legacy and (root / 'meta_eval.jsonl').exists():
        raise ValueError('Single-Selection partition contains a stale Meta-eval file')
    if sha256(root / 'excluded.json') != manifest['excluded_sha256']:
        raise ValueError('Partition exclusion record changed')
    parts, identities, owners = {}, set(), {}
    for name in roles:
        path = root / (name + '.jsonl')
        if sha256(path) != manifest['sha256'][path.name]:
            raise ValueError('Partition content changed')
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not rows:
            raise ValueError('Empty partition role')
        for row in rows:
            if row['domain'] != 'alfworld' or row['benchmark'] != 'alfworld' or row['split_role'] != name:
                raise ValueError('Invalid task scope')
            expected_split = 'valid_seen' if name == 'audit' else 'valid_unseen' if name == 'sealed_test' else 'train'
            if row.get('original_split') != expected_split or row.get('category') not in TASK_TYPES:
                raise ValueError('Partition role disagrees with the official source split/type')
            if row['task_id'] in identities or owners.get(row['split_group'], name) != name:
                raise ValueError('Duplicate task or cross-role game group')
            identities.add(row['task_id']); owners[row['split_group']] = name
        parts[name] = rows
    if manifest.get('counts') != {r: len(v) for r, v in parts.items()}:
        raise ValueError('Partition counts disagree with contents')
    return parts, manifest


def load(partition, role):
    if role not in ROLES:
        raise ValueError('Unknown ALFWorld role; Meta-eval is now part of Selection')
    parts, manifest = _read_partition(partition)
    return parts[role], manifest


def migrate_selection(partition, output):
    """Copy a verified v1 partition; retain every former holdout game in Selection."""
    root = Path(partition).resolve()
    if Path(output).exists():
        raise ValueError('Partition output must be new')
    parts, old = _read_partition(root, legacy=True)
    parts['selection'] = [{**row, 'split_role': 'selection'}
                          for row in parts['selection'] + parts.pop('meta_eval')]
    metadata = {k: old[k] for k in ('version', 'seed', 'domains', 'source_root_at_preparation')}
    metadata['selection_groups_per_type'] = old['selection_groups_per_type'] + old['meta_groups_per_type']
    metadata['migration'] = {'source_partition': str(root), 'source_manifest_sha256': sha256(root / 'manifest.json'),
        'source_policy': LEGACY_POLICY, 'operation': 'selection_union_meta_eval_without_resampling'}
    return _write_partition(output, parts, read(root / 'excluded.json'), metadata)


def verify_game(row, data_root):
    for stem in ('game', 'metadata'):
        path = contained(data_root, row[stem + '_path'])
        if sha256(path) != row[stem + '_sha256']:
            raise ValueError('ALFWorld source file changed: ' + row[stem + '_path'])
    return contained(data_root, row['game_path'])


def subset(rows, per_type=None):
    if per_type is None:
        return rows
    if type(per_type) is not int or per_type < 1:
        raise ValueError('per_type must be positive')
    groups = defaultdict(list)
    for row in rows:
        groups[row['category']].append(row)
    # Select whole groups, not annotation variants; deterministic and outcome-blind.
    selected = []
    for category in sorted(groups):
        keys = sorted({r['split_group'] for r in groups[category]})[:per_type]
        selected.extend(r for r in groups[category] if r['split_group'] in keys)
    return selected
