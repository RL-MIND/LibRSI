"""Deterministic bounded training views; raw evidence remains in the archive.

UTF-8 byte counts are a tokenizer-independent budget proxy, not actual
training tokens. The trainer reports exact encoded/consumed token diagnostics.
"""
from collections import Counter, defaultdict
import json
from common import digest, is_validation_group
from learning.pool_dedup import content_key


def estimated_tokens(sample):
    return len(json.dumps([sample.get('messages'), sample.get('target'), sample.get('tools')],
                          ensure_ascii=False).encode('utf-8'))


def _domain_balanced_fill(pending, selected, used, maximum, budget,
                          count_target, count_can_fit):
    """Rotate among least represented domains, using intact shortest samples.

    ``pending`` stays globally size ordered so each proposed addition can also
    reserve the cheapest remaining capacity for the qualification sample floor.
    A domain whose shortest sample cannot fit that reserve is skipped, rather
    than sacrificing qualification or preventing another domain from filling.
    """
    counts = Counter(sample['task']['domain'] for sample in selected)
    while pending and len(selected) < maximum:
        needed = max(0, count_target - len(selected) - 1)
        cheapest = sum(item[1] for item in pending[:needed])
        heads = {}
        for index, (sample, _, _) in enumerate(pending):
            heads.setdefault(sample['task']['domain'], index)
        candidates = []
        for domain, index in heads.items():
            _, size, _ = pending[index]
            if used + size > budget:
                continue
            reserve = cheapest
            if index < needed:
                reserve += pending[needed][1] - size
            if count_can_fit and used + size + reserve > budget:
                continue
            candidates.append((counts[domain], domain, index))
        if not candidates:
            break
        _, domain, index = min(candidates)
        sample, size, _ = pending.pop(index)
        selected.append(sample)
        used += size
        counts[domain] += 1
    return used


def _qualification_view(samples, settings, seed, qualification, initial_ids,
                        minimum_new_train):
    """Spend a hard byte budget on coverage before redundant long examples.

    This is a deterministic packing heuristic, not a qualification override.
    It never truncates trajectories, manufactures examples, changes splits,
    or reads selection/audit outcomes. The caller still checks actual readiness.
    """
    from strategies.model_policy import FAILURE_TYPES, qualify

    q = qualification or {'min_samples': 256, 'min_tasks': 40,
                          'min_domains': 4, 'min_failure_types': 2}
    initial_ids = set(initial_ids or ())
    valid = [s for s in samples if (s.get('verification') or {}).get('resolved')
             and s.get('split_role') == 'improve' and s.get('messages') and s.get('target')]
    maximum, budget = settings['max_samples'], settings['max_estimated_tokens']
    pending = []
    for sample in valid:
        pending.append((sample, estimated_tokens(sample), digest([seed, sample['sample_id']])))
    pending.sort(key=lambda item: (item[1], item[2], item[0]['sample_id']))
    selected, used = [], 0
    covered = {name: set() for name in ('tasks', 'groups', 'domains', 'failures', 'sides', 'new_train')}
    floors = {'tasks': q['min_tasks'], 'groups': q['min_tasks'],
              'domains': q['min_domains'], 'failures': q['min_failure_types'],
              'sides': 2, 'new_train': minimum_new_train}

    def traits(sample):
        side = is_validation_group(sample['split_group'])
        return {'tasks': {(sample['task']['domain'], sample['task']['task_id'])},
                'groups': {sample['split_group']}, 'domains': {sample['task']['domain']},
                'failures': set(sample.get('failure_labels') or ()) & set(FAILURE_TYPES),
                'sides': {side}, 'new_train': ({sample['sample_id']} if not side
                    and sample['sample_id'] not in initial_ids else set())}

    count_target = min(q['min_samples'], maximum, len(pending))
    count_can_fit = sum(item[1] for item in pending[:count_target]) <= budget
    while pending and len(selected) < maximum:
        needed = max(0, count_target - len(selected) - 1)
        cheapest = sum(item[1] for item in pending[:needed])
        candidates = []
        for index, item in enumerate(pending):
            sample, size, tie = item
            if used + size > budget:
                continue
            # Preserve room for the sample-count floor whenever it is possible
            # even before coverage constraints. A long multi-label sample must
            # not consume the space needed for hundreds of verified examples.
            reserve = cheapest
            if index < needed:
                reserve += pending[needed][1] - size
            if count_can_fit and used + size + reserve > budget:
                continue
            evidence = traits(sample)
            gain = sum(min(max(0, floors[key] - len(covered[key])),
                           len(values - covered[key])) for key, values in evidence.items())
            candidates.append((-gain, size, tie, sample['sample_id'], index, evidence))
        if not candidates:
            break
        negative_gain, size, _, _, index, evidence = min(candidates)
        sample = pending.pop(index)[0]
        selected.append(sample)
        used += size
        for key, values in evidence.items():
            covered[key].update(values)
        if negative_gain == 0 or all(len(covered[key]) >= floor for key, floor in floors.items()):
            # Keep coverage, then balance domain counts rather than allowing
            # one short-trajectory source to consume the entire remaining view.
            used = _domain_balanced_fill(pending, selected, used, maximum, budget,
                                        count_target, count_can_fit)
            break
    summary = qualify(selected, q['min_samples'], q['min_tasks'], q['min_domains'], q['min_failure_types'])
    summary.update(independent_task_groups=len({s['split_group'] for s in selected}),
                   train_samples=sum(not is_validation_group(s['split_group']) for s in selected),
                   validation_samples=sum(is_validation_group(s['split_group']) for s in selected),
                   domain_samples=dict(sorted(Counter(s['task']['domain'] for s in selected).items())),
                   new_verified_train_samples=sum(not is_validation_group(s['split_group'])
                       and s['sample_id'] not in initial_ids for s in selected))
    return selected, used, {'selection': 'qualification_then_size_v1',
                           'fill_selection': 'domain_balanced_shortest_v1',
                           'qualification': q, 'actual_coverage': summary,
                           'library_samples': len(samples), 'eligible_library_samples': len(valid),
                           'sample_floor_byte_lower_bound_fits': count_can_fit,
                           'packing_is_heuristic': True,
                           'truncated_samples': 0}


def build(samples, settings, seed, *, qualification=None, initial_ids=None,
          minimum_new_train=0):
    if settings.get('selection') == 'all_eligible_v1':
        if settings.get('max_samples') is not None or settings.get('max_estimated_tokens') is not None:
            raise ValueError('Full-pool snapshot must not truncate the library')
        valid = [s for s in samples if (s.get('verification') or {}).get('resolved')
                 and s.get('split_role') == 'improve' and s.get('messages') and s.get('target')]
        if len(valid) != len(samples):
            raise ValueError('Full-pool snapshot contains unqualified provenance')
        if len({s['sample_id'] for s in valid}) != len(valid):
            raise ValueError('Full-pool snapshot contains duplicate sample IDs')
        return _manifest(valid, settings, seed, sum(map(estimated_tokens, valid)),
                         {'selection': 'all_eligible_v1', 'library_samples': len(samples),
                          'selected_samples': len(valid), 'truncated_samples': 0})
    if settings.get('selection') == 'qualification_then_size_v1':
        result, used, details = _qualification_view(samples, settings, seed,
            qualification, initial_ids, minimum_new_train)
        return _manifest(result, settings, seed, used, details)
    if settings.get('selection') not in (None, 'stratified_v1'):
        raise ValueError('Unknown training snapshot selection strategy')
    groups = defaultdict(list)
    for sample in samples:
        labels = tuple(sorted(sample.get('failure_labels') or ['stability']))
        group = (sample.get('category', sample['task']['domain']), is_validation_group(sample['split_group']), labels)
        groups[group].append(sample)
    # First spread task groups within strata. Every choice is independent of
    # held-out outcomes; a byte-heavy sample cannot silently exceed the budget.
    buckets = []
    for key in sorted(groups):
        tasks = defaultdict(list)
        for sample in groups[key]:
            tasks[sample['split_group']].append(sample)
        ordered = [sorted(v, key=lambda s: digest([seed, s['sample_id']])) for _,v in sorted(tasks.items())]
        buckets.append([s for depth in range(max(map(len,ordered))) for v in ordered for s in v[depth:depth+1]])
    result, used, index = [], 0, 0
    while len(result) < settings['max_samples'] and any(buckets):
        bucket = buckets[index % len(buckets)]; index += 1
        if not bucket: continue
        sample = bucket.pop(0); size = estimated_tokens(sample)
        if used + size <= settings['max_estimated_tokens']:
            result.append(sample); used += size
    return _manifest(result, settings, seed, used)


def _manifest(result, settings, seed, used, details=None):
    manifest = {'schema_version': 1, 'selection_seed': seed, 'budget': settings,
        'estimated_token_budget_units': used, 'estimator': 'utf8-json-bytes-v1',
        'samples': [{'id': s['sample_id'], 'content_sha256': content_key(s, cross_split=True),
                     'group': s['split_group']} for s in result]}
    if details is not None:
        manifest['packing'] = details
    manifest['sha256'] = digest(manifest)
    return result, manifest


def verify(pool_path, manifest_path):
    from common import read_json, read_jsonl
    doc=read_json(manifest_path)
    if doc.get('sha256')!=digest({k:v for k,v in doc.items() if k!='sha256'}):
        raise ValueError('Snapshot manifest changed')
    samples=read_jsonl(pool_path)
    actual=[{'id':s['sample_id'],'content_sha256':content_key(s,cross_split=True),
             'group':s['split_group']} for s in samples]
    if actual!=doc['samples']:raise ValueError('Training snapshot content differs from manifest')
    return doc
