"""Fixed, replay-verified Improve positives for native SPIN; no online relabeling."""
import copy
from pathlib import Path

from .campaign import bootstrap
bootstrap()
from .evaluation import POLICY
from .harness import initial, render
from .io import digest, sha256, read
from .learning_samples import validate_pool
from .tasks import load
from learning.ordered_pool import load as load_pool
from librsi.operators.gepa import split_improve
from librsi.operators.spin_data import balanced_limit, validate_pair


def demonstrations(pool, rows, *, expected_sha256=None):
    if expected_sha256 is not None and sha256(pool) != expected_sha256:
        raise ValueError('SPIN fixed demonstration pool changed')
    records = load_pool(pool)
    if not records:
        raise ValueError('SPIN requires a nonempty verified ALFWorld Improve demonstration pool')
    if any(s.get('origin') != 'alfworld_student' or
           s.get('verification', {}).get('alignment_version') != 'alfworld-rerest-v1' for s in records):
        raise ValueError('SPIN positives require native successful Student trajectories with replay proofs')
    validate_pool(records, rows)
    examples = []
    for sample in records:
        trace = read(Path(sample['verification']['episode']) / 'trajectory.json')
        if trace.get('available_actions') is not False:
            raise ValueError('SPIN demonstrations must use the unaided native observation protocol')
        if sample['messages'][0] != {'role': 'system', 'content': render(POLICY, initial())}:
            raise ValueError('SPIN demonstrations must use the fixed initial ALFWorld Harness')
        value = {'domain': 'alfworld', 'task_id': str(sample['task']['task_id']), 'split_role': 'improve',
            'split_group': sample['split_group'], 'category': sample['category'],
            'messages': copy.deepcopy(sample['messages']), 'real': copy.deepcopy(sample['target']),
            'sample_id': sample['sample_id']}
        value['example_id'] = digest(value)
        examples.append(value)
    return examples


def for_rows(examples, rows):
    return [copy.deepcopy(e) for row in rows for e in examples if e['task_id'] == str(row['task_id'])]


def split_examples(examples, rows, params, seed):
    train, val = split_improve(rows, seed, params['train_size'], params['val_size'], domain='alfworld')
    if len(train) != params['train_size'] or len(val) != params['val_size']:
        raise ValueError('SPIN Improve partition is too small for the requested train/validation groups')
    train = balanced_limit(for_rows(examples, train), params['max_pairs'])
    val = balanced_limit(for_rows(examples, val), params['max_validation_pairs'])
    if not train or not val:
        raise ValueError('SPIN fixed demonstrations must cover both Improve train and internal validation groups')
    return train, val


def validate_request(request):
    """Recheck positive provenance and disjointness inside the training process."""
    contract = request['alfworld_demonstrations']
    partition = Path(contract['partition'])
    if sha256(partition / 'manifest.json') != contract['partition_sha256']:
        raise ValueError('SPIN demonstration partition changed')
    source, _ = load(partition, 'improve')
    allowed = {r['task_id']: r for r in source}
    rows = contract['rows']
    if (not rows or len({r['task_id'] for r in rows}) != len(rows)
            or any(allowed.get(r['task_id']) != r for r in rows)):
        raise ValueError('SPIN demonstration allowlist differs from immutable Improve')
    examples = demonstrations(contract['pool'], rows, expected_sha256=contract['pool_sha256'])
    train, val = split_examples(examples, rows, request['params'], contract['split_seed'])
    for key, selected in (('pairs', train), ('validation', val)):
        allowed_examples = {e['example_id']: e for e in selected}
        if not request[key]:
            raise ValueError('SPIN requires nonempty train and validation pairs')
        for pair in request[key]:
            validate_pair(pair, allowed_examples)
    if {p['split_group'] for p in request['pairs']} & {p['split_group'] for p in request['validation']}:
        raise ValueError('SPIN train/validation groups overlap')
    return examples
