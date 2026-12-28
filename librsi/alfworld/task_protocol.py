"""One immutable task roster for all formal ALFWorld methods.

The experiment/model seed never changes membership. Method-specific searches,
internal validation and training qualification remain owned by each method.
"""
import copy
from pathlib import Path

from .io import digest, read, sha256

NAME = 'alfworld-500-v1'
COUNTS = {'improve': 500, 'selection': 180, 'audit': 140}
RESOURCE = Path(__file__).resolve().parents[1] / 'resources/alfworld_500_protocol.json'
SHA256 = 'fc342a3f9024975068282322a685695427866b5abe2412fb12d03574b2c1badb'


def roster():
    if sha256(RESOURCE) != SHA256:
        raise ValueError('ALFWorld task protocol resource changed')
    return read(RESOURCE)


def selector(config, legacy_subset, *, domain='alfworld'):
    """Bind before any role is loaded; fail closed on competing subset rules."""
    name = config.get('task_protocol')
    if name is None:
        return legacy_subset
    if domain != 'alfworld' or name != NAME:
        raise ValueError('Unknown or incompatible ALFWorld task_protocol')
    if config.get('subsets') != dict.fromkeys(COUNTS) or 'fixed_improve' in config:
        raise ValueError('ALFWorld task_protocol owns membership; subsets must all be null and fixed_improve absent')
    frozen = roster()['roles']

    def select(source, size=None):
        if size is not None or not source:
            raise ValueError('ALFWorld task protocol requires a nonempty full source role')
        role = source[0]['split_role']
        if role not in COUNTS or any(r['split_role'] != role for r in source):
            raise ValueError('ALFWorld task protocol forbids mixed or unknown roles')
        indexed = {r['task_id']: r for r in source}
        if len(indexed) != len(source):
            raise ValueError('Duplicate ALFWorld source task')
        expected = frozen[role]
        if role != 'improve' and len(source) != COUNTS[role]:
            raise ValueError('ALFWorld requires merged Selection 180 and Audit 140')
        for row in expected:
            if indexed.get(row['task_id']) != row:
                raise ValueError('ALFWorld protocol task missing or changed: ' + row['task_id'])
        # Canonical order also fixes recorded hashes regardless of source order.
        return copy.deepcopy(expected)

    return select


def binding(config):
    if config.get('task_protocol') != NAME:
        return None
    doc = roster()
    return {'name': NAME, 'resource_sha256': SHA256, 'membership_seed': doc['membership_seed'],
            'counts': COUNTS.copy(), 'rows_sha256': {r: digest(rows) for r, rows in doc['roles'].items()},
            'internal_split_policy': 'method_native; no shared 64/32/24 allocation'}
