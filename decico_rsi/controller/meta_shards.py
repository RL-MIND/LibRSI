"""Precommitted disjoint meta-evaluation shards; all remain excluded from learning."""
from common import digest


def assign(rows, count, domains):
    if type(count) is not int or count < 1:
        raise ValueError('Need a positive shard count')
    from collections import defaultdict
    groups = defaultdict(list)
    for row in rows:
        groups[row.get('split_group', digest([row['domain'], str(row['task_id'])]))].append(row)
    shards = [[] for _ in range(count)]
    sizes = [{d: 0 for d in domains} for _ in range(count)]
    for group in sorted(groups, key=lambda g: digest(['meta-shard-v2',g])):
        members = groups[group]
        ds = {r['domain'] for r in members}
        chosen = min(range(count), key=lambda i: (sum(sizes[i][d] for d in ds), i))
        for row in members:
            shards[chosen].append([row['domain'], str(row['task_id'])])
            sizes[chosen][row['domain']] += 1
    manifest = {'meta_shards': shards, 'domains': domains}
    for i in range(count):
        select(rows, manifest, i)
    return shards


def select(rows, manifest, shard=None):
    shards = manifest.get('meta_shards')
    if shards is None:
        if shard is not None:
            raise ValueError('Partition has no precommitted meta shards')
        return rows
    if type(shard) is not int or not 0 <= shard < len(shards):
        raise ValueError('Sharded partition requires an explicit valid meta shard')
    expected = {(r['domain'], str(r['task_id'])) for r in rows}
    seen = set()
    for group in shards:
        keys = {tuple(k) for k in group}
        if not keys or len(keys) != len(group) or seen & keys:
            raise ValueError('Meta shards overlap or contain duplicates')
        if {k[0] for k in keys} != set(manifest['domains']):
            raise ValueError('Each meta shard must cover every domain')
        seen.update(keys)
    if seen != expected or len(expected) != len(rows):
        raise ValueError('Meta shards must exactly cover the reserved tasks')
    assignment = {tuple(k): i for i, group in enumerate(shards) for k in group}
    seen_groups = {}
    for row in rows:
        group = row.get('split_group')
        current = assignment[(row['domain'], str(row['task_id']))]
        if group and group in seen_groups and seen_groups[group] != current:
            raise ValueError('Related group crosses meta shards')
        if group: seen_groups[group] = current
    selected = {tuple(k) for k in shards[shard]}
    return [r for r in rows if (r['domain'], str(r['task_id'])) in selected]


def reservation_name(shard):
    return 'meta-eval-use.json' if shard is None else f'meta-eval-use-{shard:03d}.json'
