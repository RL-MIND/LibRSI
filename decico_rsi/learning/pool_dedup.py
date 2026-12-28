"""Stable content deduplication with qualification floors; never invent samples."""
from collections import Counter

from common import digest, is_validation_group
from learning.trajectories import _semantic_context, normalized_response
from strategies.model_policy import FAILURE_TYPES

VERSION = 'semantic-content-with-qualification-floor-v1'


def _valid(sample):
    return bool((sample.get('verification') or {}).get('resolved')
                and sample.get('split_role') == 'improve'
                and sample.get('messages') and sample.get('target'))


def content_key(sample, cross_split=False):
    """Ignore sample/provenance/call IDs; preserve domain and train/validation side."""
    try:
        context = _semantic_context(sample.get('messages') or [])
        target = normalized_response(sample.get('target') or {}, include_ids=False)
    except (ValueError, TypeError, KeyError):
        # Malformed records are not made equivalent by lossy normalization.
        return digest(['unparsed', sample])
    return digest([sample['task']['domain'], sample.get('split_role'), _valid(sample),
                   None if cross_split else is_validation_group(sample['split_group']), context, target, sample.get('tools')])


def strict_deduplicate(samples):
    kept, seen, removed, provenance = [], {}, [], {}
    for sample in samples:
        key = content_key(sample, cross_split=True)
        provenance.setdefault(key, []).append({'sample_id': sample['sample_id'],
            'task': sample['task'], 'split_group': sample['split_group']})
        if key in seen:
            removed.append(sample['sample_id'])
        else:
            seen[key] = sample['sample_id']
            kept.append(sample)
    return kept, {'version': 'strict-content-v2', 'input_samples': len(samples),
        'output_samples': len(kept), 'removed_sample_ids': removed,
        'removed_samples': len(removed), 'retained_duplicates': 0,
        'unique_content_samples': len(kept), 'provenance': provenance}


def deduplicate(samples, qualification, strict=False):
    """Keep the first equivalent sample, retaining duplicates needed by current floors.

    Floors use the live scheduler's qualification. Already insufficient pools
    are not padded, and no existing qualification dimension is made worse.
    Different train/validation sides are never merged or reassigned.
    """
    if strict:
        return strict_deduplicate(samples)
    q = {'min_samples': 200, 'min_tasks': 20, 'min_domains': 2, 'min_failure_types': 2,
         **(qualification or {})}
    valid = [_valid(s) for s in samples]
    traits = [({'tasks': [(s['task']['domain'], s['task']['task_id'])],
                'domains': [s['task']['domain']],
                'failures': sorted(set(s.get('failure_labels') or []) & set(FAILURE_TYPES)),
                'sides': [is_validation_group(s['split_group'])]} if good else {})
              for s, good in zip(samples, valid)]
    counters = {name: Counter(v for t in traits for v in t.get(name, []))
                for name in ('tasks', 'domains', 'failures', 'sides')}
    floors = {name: min(len(counters[name]), limit) for name, limit in (
        ('tasks', q['min_tasks']), ('domains', q['min_domains']),
        ('failures', q['min_failure_types']), ('sides', 2))}
    total, verified = len(samples), sum(valid)
    total_floor, verified_floor = min(total, q['min_samples']), min(verified, q['min_samples'])
    seen, kept, duplicates, removed = set(), [], 0, []
    for index, sample in enumerate(samples):
        key = content_key(sample)
        duplicate = key in seen
        seen.add(key)
        duplicates += int(duplicate)
        removable = (duplicate and total > total_floor
                     and (not valid[index] or verified > verified_floor))
        if removable:
            removable = all(not (counters[name][v] == 1 and len(counters[name]) <= floors[name])
                            for name, values in traits[index].items() for v in values)
        if not removable:
            kept.append(sample)
            continue
        total -= 1
        verified -= int(valid[index])
        for name, values in traits[index].items():
            for value in values:
                counters[name][value] -= 1
                if not counters[name][value]:
                    del counters[name][value]
        removed.append(sample['sample_id'])
    return kept, {'version': VERSION, 'input_samples': len(samples), 'output_samples': len(kept),
                  'unique_content_samples': len(seen), 'duplicate_samples': duplicates,
                  'removed_samples': len(removed), 'retained_duplicates': duplicates - len(removed),
                  'minimum_samples': q['min_samples'], 'verified_samples': verified,
                  'qualification': q, 'removed_sample_ids': removed,
                  'retention_reason': 'sample floor, qualification coverage, or train/validation coverage'}
