"""Checkpoint-owned, context-bound queue for a subsequent Model iteration."""
import copy
from common import BASE_MODEL, digest
from controller.state_assets import fingerprint
from controller.assistance_protocol import settings


def empty():
    return {'schema_version': 1, 'contexts': {}, 'requests': []}


def context(state, config, policy, partition_manifest):
    doc = {'state': state, 'assets': fingerprint(state), 'base': str(BASE_MODEL),
           'config': config, 'recipe_policy': policy, 'partition': partition_manifest}
    return digest(doc)


def claim(queue, context_sha, diagnosis, policy, iteration):
    ctx = queue['contexts'].setdefault(context_sha, {
        'failure_priorities': sorted((diagnosis.get('counts') or {}),
                                     key=lambda k: (-(diagnosis['counts'][k]), k))[:policy.get('failure_priorities_top', 2)]})
    for item in queue['requests']:
        if item['status'] == 'pending' and item['context_sha256'] != context_sha:
            item['status'] = 'stale'
        if item['status'] == 'claimed' and item['consumed_by_iteration'] == iteration:
            if item['context_sha256'] != context_sha:
                raise ValueError('Claimed advice context changed')
            return item, ctx['failure_priorities']
    for item in queue['requests']:
        if item['status'] == 'pending' and item['context_sha256'] == context_sha:
            item.update(status='claimed', consumed_by_iteration=iteration)
            return item, ctx['failure_priorities']
    return None, ctx['failure_priorities']


def register(queue, context_sha, record, evidence, config):
    trigger = record.get('model_failure_kind')
    if (record.get('proposal_source') != 'student_initial' or
            trigger not in settings(config)['model']['trigger_on']):
        return None
    # One escalation chain per formal context, including declined/failed advice.
    for item in queue['requests']:
        if item['context_sha256'] == context_sha:
            return item['request_id']
    request_id = digest([context_sha, record['iteration'], trigger])
    queue['requests'].append({'request_id': request_id, 'context_sha256': context_sha,
                              'trigger_iteration': record['iteration'], 'trigger_kind': trigger,
                              'evidence': copy.deepcopy(evidence), 'status': 'pending',
                              'consumed_by_iteration': None})
    return request_id


def resolve(queue, request_id, record):
    for item in queue['requests']:
        if item['request_id'] == request_id:
            trials = record.get('nested', {}).get('trials', [])
            outcome = record.get('reason', 'outer_accepted' if record.get('accepted') else 'outer_rejected')
            if trials and trials[-1].get('rejected'):
                outcome = trials[-1]['reason']
            item.update(status='resolved', outcome=outcome,
                        accepted=bool(record.get('accepted')))
            return
    raise ValueError('Advice request not found')


def expire(queue):
    for item in queue['requests']:
        if item['status'] == 'pending':
            item['status'] = 'expired'
