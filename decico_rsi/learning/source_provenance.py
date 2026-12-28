"""Hash-bound source lineage and one group-weighted joint training observation.

This is predictive attribution, not causal credit. Draws, assistant turns and
variants never increase a parent group's total weight. Reference samples remain
unchanged, including the independently rebuildable BFCL verification proof.
"""
from collections import defaultdict
from pathlib import Path

from common import digest, file_sha256, is_validation_group, read_json, read_jsonl, write_json
from learning.action_evidence import sample_binding
from learning.pool_dedup import content_key
from learning.snapshot import verify as verify_snapshot
from infra import InspectionRequired


def record_action(path, decision, payload):
    doc = {'decision': decision, 'payload': payload}
    doc['sha256'] = digest(doc)
    path = Path(path)
    if payload['local_success'] is None:
        # A budget/infra interruption is not a terminal local result. Keep
        # its audit receipt without occupying the action's immutable final
        # filename; a later lawful completion may settle that same decision.
        path = path.with_name('source-action-pending-' + doc['sha256'] + '.json')
    if path.exists() and read_json(path) != doc:
        raise InspectionRequired('Data source provenance changed: ' + str(path))
    write_json(path, doc)


def build(config, run_root, preparation_root, pool_path, initial_samples):
    """Describe the exact current snapshot; never infer ownership from counts."""
    root, pool = Path(preparation_root).resolve(), Path(pool_path).resolve()
    if not pool.is_relative_to(root):
        raise InspectionRequired('Data snapshot leaves its preparation root')
    snapshot = pool.parent / 'snapshot-manifest.json'
    verify_snapshot(pool, snapshot)
    actions, owners, pending_samples = {}, defaultdict(list), set()
    # Terminal receipts take precedence over historical censored receipts.
    # All receipts are still hash-checked, even when a later result settled
    # the same action.
    paths = sorted(root.rglob('source-action.json')) + sorted(root.rglob('source-action-pending-*.json'))
    for path in paths:
        doc = read_json(path)
        if doc.get('sha256') != digest({k: v for k, v in doc.items() if k != 'sha256'}):
            raise InspectionRequired('Data source action receipt changed')
        decision, payload = doc['decision'], doc['payload']
        ident = decision['decision_id']
        from controller import decision_router
        from librsi.operators.student_data_routing import CONTRACT, Store
        store = (Store(config, run_root) if decision.get("source_policy") == CONTRACT
                 else decision_router.store(config, run_root))
        status = (store.status(ident) if decision.get('source_policy') == CONTRACT
                  else store.status(ident, include_rewards=False))
        original = store.decision(ident)
        if (status is None or original['decision'] != decision
                or payload['local_success'] is not None and (
                    status['status'] != 'completed'
                    or status['outcome']['success'] != payload['local_success'])):
            raise InspectionRequired('Data provenance has no matching completed source decision')
        if payload['local_success'] is None and ident in actions:
            if actions[ident]['local_success'] is None:
                pending_samples.update(payload['new_sample_ids'])
            continue
        action = {'decision_id': ident, 'decision': decision, 'local_success': payload['local_success'],
                  'new_sample_ids': payload['new_sample_ids'], 'source_receipt': str(path),
                  'source_receipt_sha256': file_sha256(path)}
        if ident in actions and actions[ident] != action:
            raise InspectionRequired('Conflicting Data source receipts')
        actions[ident] = action
        # Censored sources remain explicitly unknown, never eligible for a
        # completed-action reward even if their partial samples are retained.
        if payload['local_success'] is not True:
            if payload['local_success'] is None:
                pending_samples.update(payload['new_sample_ids'])
            continue
        bindings = payload.get('new_sample_bindings')
        if (not isinstance(bindings, list)
                or [entry.get('sample_id') for entry in bindings] != payload['new_sample_ids']
                or len(set(payload['new_sample_ids'])) != len(bindings)
                or any(not entry.get('sample_sha256') or not entry.get('content_sha256')
                       or 'execution_arm' not in entry for entry in bindings)):
            raise InspectionRequired('Data source lacks execution-bound sample evidence; use a new run directory')
        for binding in bindings:
            owners[binding['sample_id']].append((ident, binding))
    initial_ids = {s['sample_id'] for s in initial_samples}
    initial_content = {content_key(s, cross_split=True) for s in initial_samples}
    samples, unmatched_claims = [], []
    for sample in read_jsonl(pool):
        sid, content = sample['sample_id'], content_key(sample, cross_split=True)
        binding = sample_binding(sample)
        matched = []
        for ident, claimed in owners.get(sid, []):
            expected_arm = {'student_retry': 'student_probe',
                            'temporary_harness': 'temporary_harness',
                            'teacher': 'teacher'}.get(actions[ident]['decision']['action'])
            actual_arm = binding['execution_arm']
            if (claimed == binding
                    and (actual_arm is None or actual_arm == expected_arm)):
                matched.append(ident)
            else:
                unmatched_claims.append({'decision_id': ident, 'sample_id': sid,
                    'reason': 'retained_execution_does_not_match_selected_source'})
        if len(matched) > 1:
            raise InspectionRequired('A retained execution claims multiple logical source owners')
        if sid in initial_ids or content in initial_content:
            source = {'kind': 'background', 'background_kind': 'existing_pool'}
        elif matched:
            source = {'kind': 'decision', 'decision_id': matched[0]}
        elif sid in pending_samples:
            source = {'kind': 'background', 'background_kind': 'unattributed_assistance'}
        else:
            arm = (sample.get('assistance') or {}).get('arm')
            source = {'kind': 'background', 'background_kind': (
                'teacher_rescue' if arm == 'teacher_rescue' else
                'helper_probe' if arm in ('student_probe', 'student_initial') else
                'unattributed_assistance' if arm else 'unrouted_new_data')}
        samples.append({'sample_id': sid, 'content_sha256': content,
                        'split_group': sample['split_group'], 'domain': sample['task']['domain'],
                        'validation': is_validation_group(sample['split_group']), 'source': source})
    doc = {'schema_version': 1, 'scope': 'predictive_attribution_not_causal',
           'pool_path': str(pool), 'pool_sha256': file_sha256(pool),
           'snapshot_manifest_sha256': file_sha256(snapshot),
           'preparation_root': str(root), 'run_root': str(Path(run_root).resolve()),
           'background_context': dict(config.get('_bayesian_runtime_context') or {}),
           'initial_sample_ids': sorted(initial_ids), 'actions': actions, 'samples': samples,
           'unmatched_source_claims': unmatched_claims,
           'ownership_binding': 'exact_retained_sample_and_selected_execution_arm'}
    doc['sha256'] = digest(doc)
    path = root / 'source-provenance.json'
    write_json(path, doc)
    return {'path': str(path), 'sha256': file_sha256(path), 'pool_sha256': doc['pool_sha256'],
            'snapshot_manifest_sha256': doc['snapshot_manifest_sha256']}


def joint_training_provenance(pool_path, provenance_path, training_result_path):
    """One mass per actually consumed parent group, shared by its sources.

Each source within a group shares equal mass, irrespective of how many turns,
variants or repeat draws it contributed. The returned components sum to one.
Callers must submit one joint likelihood, not one copied reward per source.
"""
    pool, provenance, result_path = map(Path, (pool_path, provenance_path, training_result_path))
    doc, result = read_json(provenance), read_json(result_path)
    if (doc.get('sha256') != digest({k: v for k, v in doc.items() if k != 'sha256'})
            or pool.resolve() != Path(doc['pool_path']).resolve()
            or file_sha256(pool) != doc['pool_sha256']):
        raise InspectionRequired('Training provenance/pool binding changed')
    snapshot = pool.parent / 'snapshot-manifest.json'
    if file_sha256(snapshot) != doc['snapshot_manifest_sha256']:
        raise InspectionRequired('Training snapshot manifest changed')
    verify_snapshot(pool, snapshot)
    training_request_path = result_path.parent.parent / 'request.json'
    completion_marker = result_path.parent / 'completed-request.sha256'
    request = read_json(training_request_path)
    if (request.get('pool_sha256') != doc['pool_sha256']
            or completion_marker.read_text(encoding='utf-8').strip() != digest(request)):
        raise InspectionRequired('Training result lacks a completed request for this exact pool')
    actual = {s['sample_id']: s for s in read_jsonl(pool)}
    entries = {s['sample_id']: s for s in doc['samples']}
    if len(entries) != len(doc['samples']) or set(actual) != set(entries):
        raise InspectionRequired('Provenance sample identities differ from the training pool')
    for sid, sample in actual.items():
        entry = entries[sid]
        if (entry['content_sha256'] != content_key(sample, cross_split=True)
                or entry['split_group'] != sample['split_group']
                or entry['validation'] != is_validation_group(sample['split_group'])):
            raise InspectionRequired('Provenance sample content/group changed')
    for action in doc['actions'].values():
        if file_sha256(action['source_receipt']) != action['source_receipt_sha256']:
            raise InspectionRequired('Data source evidence changed after snapshot')
    consumed = result.get('receipt', {}).get('consumed')
    if (not isinstance(consumed, list) or not consumed
            or result.get('receipt', {}).get('optimizer_steps', 0) < 1):
        raise InspectionRequired('No completed optimization with actual consumed sample IDs')
    counts = defaultdict(int)
    for sid in consumed:
        counts[sid] += 1
    reported = result.get('sample_diagnostics', {}).get('consumed', {}).get('sample_counts')
    if reported != dict(counts):
        raise InspectionRequired('Training consumption ledgers disagree')
    if set(counts) - set(entries):
        raise InspectionRequired('Trainer consumed samples outside the sealed Data snapshot')
    groups, component_info = defaultdict(set), {}
    for sid in counts:
        entry = entries[sid]
        if entry['validation']:
            raise InspectionRequired('Validation sample was consumed for training')
        source = entry['source']
        if source['kind'] == 'decision':
            ident = source['decision_id']
            action = doc['actions'][ident]
            if action['local_success'] is not True:
                raise InspectionRequired('Uncompleted source cannot receive joint gain credit')
            component = {'kind': 'decision', 'decision_id': ident, 'decision': action['decision']}
        else:
            ident = 'background:' + source['background_kind']
            component = {'kind': 'background_pool', 'background_kind': source['background_kind'],
                         'background_context': doc['background_context']}
        groups[entry['split_group']].add(ident)
        component_info[ident] = component
    mass, source_groups = defaultdict(float), defaultdict(list)
    for group, sources in sorted(groups.items()):
        for ident in sorted(sources):
            mass[ident] += 1 / len(groups) / len(sources)
            source_groups[ident].append(group)
    components = [{**component_info[ident], 'component_id': ident, 'weight': mass[ident],
                   'consumed_groups': source_groups[ident]} for ident in sorted(mass)]
    consumed_decisions = {c['decision_id'] for c in components if c['kind'] == 'decision'}
    return {'schema_version': 1, 'scope': 'predictive_attribution_not_causal',
            'components': components, 'consumed_group_count': len(groups),
            'consumed_unique_samples': len(counts), 'actual_draws': len(consumed),
            'weighting': 'one_unit_per_consumed_parent_group_shared_equally_by_its_distinct_sources',
            'has_decision_credit': bool(consumed_decisions),
            'unconsumed_successful_decisions': [ident for ident, action in sorted(doc['actions'].items())
                if action['local_success'] is True and ident not in consumed_decisions],
            'zero_local_decisions': [ident for ident, action in sorted(doc['actions'].items())
                if action['local_success'] is False],
            'pending_decisions': [ident for ident, action in sorted(doc['actions'].items())
                if action['local_success'] is None],
            'pool_sha256': file_sha256(pool), 'provenance_sha256': file_sha256(provenance),
            'training_result_sha256': file_sha256(result_path),
            'training_request_sha256': digest(request),
            'formal_reward_observations': 1 if consumed_decisions else 0}
