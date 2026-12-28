"""Replayable task-type-stratified BFCL diagnostic sampling."""
from collections import Counter
from common import digest


def sample(rows, iteration, bfcl_count=40, seed=0):
    if any(r.get('split_role') != 'improve' for r in rows):
        raise ValueError('Diagnostic sampling accepts improve rows only')
    if any(type(n) is not int or n < 0 for n in (iteration, bfcl_count)):
        raise ValueError('Sampling counts and iteration must be nonnegative integers')
    keys = [(r['domain'], str(r['task_id'])) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate diagnostic task identity')
    if any(r.get('domain') != 'bfcl' or r.get('benchmark') != 'bfcl' for r in rows):
        raise ValueError('Diagnostic sampling requires BFCL tasks')
    groups = {}
    for row in rows:
        if row.get('benchmark') == 'bfcl':
            if not row.get('category'):
                raise ValueError('BFCL diagnostic task is missing category')
            groups.setdefault(row['category'], []).append(row)
    def rotate(items, count, offset):
        if count > len(items):
            raise ValueError('Insufficient distinct improve tasks for requested sampling')
        if not count:
            return []
        start = offset % len(items)
        return (items[start:] + items[:start])[:count]
    chosen = []
    # Equal quotas by category, redistributing only if a category is exhausted.
    # Replay the tiny quota history so remainder allocations also rotate fairly.
    quotas, consumed = {}, dict.fromkeys(groups, 0)
    names = sorted(groups)
    if bfcl_count > sum(map(len, groups.values())):
        raise ValueError('Insufficient BFCL improve tasks for requested sampling')
    for round_id in range(iteration + 1):
        quotas = dict.fromkeys(names, 0)
        order = names[round_id % len(names):] + names[:round_id % len(names)] if names else []
        for _ in range(bfcl_count):
            eligible = [name for name in order if quotas[name] < len(groups[name])]
            category = min(eligible, key=lambda name: quotas[name])
            quotas[category] += 1
        if round_id < iteration:
            for name in names:
                consumed[name] += quotas[name]
    for name in names:
        ordered = sorted(groups[name], key=lambda r: digest([seed, name, r['task_id']]))
        chosen.extend(rotate(ordered, quotas[name], consumed[name]))
    receipt = {'schema_version': 1, 'iteration': iteration, 'seed': seed,
               'bfcl_tasks': bfcl_count,
               'bfcl_by_category': quotas, 'total': len(chosen),
               'by_domain': dict(Counter(r['domain'] for r in chosen)),
               'task_ids': [[r['domain'], str(r['task_id'])] for r in chosen],
               'rows_sha256': digest(chosen),
               'method': 'Equal-category BFCL circular rotation'}
    return chosen, receipt
