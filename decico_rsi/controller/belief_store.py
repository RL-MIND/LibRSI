"""Single-controller, atomic decision/outcome receipts with replayable counts.

Outcomes are the source of truth, not a second mutable counter checkpoint.
Persist a decision before dispatch. Its request excludes the current posterior,
so resuming after an observation cannot cause another draw.
"""
from pathlib import Path
import json
import math

from common import digest, read_json, write_json
from controller.belief import posterior
from controller.belief_events import CONTRACT_VERSION, FAILURE_TYPES, MEASUREMENT_KINDS, success_contract
from infra import InspectionRequired


class BeliefIntegrityError(InspectionRequired):
    pass


def _json_snapshot(value):
    """Reject non-finite metrics and non-string keys; detach caller-owned data."""
    def check(item):
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError('Evidence object keys must be strings')
            for child in item.values():
                check(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check(child)
    check(value)
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError('Evidence must be finite JSON data') from exc


class BeliefStore:
    def __init__(self, run_root, namespace):
        from project_paths import output_path
        self.root = output_path(Path(run_root) / "bayesian", label="Bayesian records")
        self.namespace = {"contract": CONTRACT_VERSION, **namespace}
        self.tree_version = self.namespace.get('decision_tree_version')
        self.tree = self.tree_version in (1, 2)
        self.contextual = self.tree_version == 2
        from controller import inner_reward
        self.inner_reward_settings = inner_reward.settings({'fixed3': {
            'inner_reward': self.namespace.get('inner_reward')}})
        if self.inner_reward_settings is not None and not self.contextual:
            raise ValueError('Staged inner rewards require contextual decision tree version 2')
        path = self.root / "manifest.json"
        if path.exists() and read_json(path) != self.namespace:
            raise BeliefIntegrityError("Bayesian protocol/seed changed; use a fresh run")
        if not path.exists():
            write_json(path, self.namespace)

    def _path(self, kind, decision_id):
        return self.root / kind / (digest(decision_id) + ".json")

    def decision(self, decision_id):
        path = self._path("decisions", decision_id)
        if not path.exists():
            return None
        try:
            record = read_json(path)
            if (digest(record["request"]) != record["request_sha256"] or
                    digest(record["decision"]) != record["decision_sha256"] or
                    record["decision"]["decision_id"] != decision_id):
                raise BeliefIntegrityError("Bayesian decision receipt changed")
            if self.tree:
                self._validate_tree_decision(record['request'], record['decision'])
        except (KeyError, TypeError, ValueError) as exc:
            raise BeliefIntegrityError('Malformed Bayesian decision receipt') from exc
        return record

    def _validate_tree_decision(self, request, decision):
        _json_snapshot(request)
        _json_snapshot(decision)
        legal = request['legal_actions']
        if (not isinstance(legal, list) or not legal or len(set(legal)) != len(legal)
                or any(not isinstance(action, str) or not action for action in legal)
                or decision['action'] not in legal or decision['legal_actions'] != legal
                or request['decision_id'] != decision['decision_id']
                or decision['input_sha256'] != digest(request)
                or decision['node'] != request['node']
                or decision['group'] != request['group']
                or request['group']['node'] != request['node']
                or request['group']['primary_failure'] not in (*FAILURE_TYPES, 'unknown')
                or decision.get('status') != 'selected'
                or digest(decision.get('context')) != digest(request.get('context'))
                or any(request.get(key) != value or decision.get(key) != value for key, value in {
                    'decision_tree_version': self.tree_version,
                    'context_role': 'observed_features_and_audit_metadata' if self.contextual else 'audit_only',
                    'conditioning': 'node_failure_action',
                    'success_contract': success_contract(request['node'])}.items())):
            raise BeliefIntegrityError('Decision-tree action/request contract changed')
        if self.contextual:
            from controller import contextual_belief as contextual
            from controller import inner_reward
            features = contextual.features(request['node'], request['group']['primary_failure'],
                                           (request.get('context') or {}).get('learning_context'))
            head = contextual.head(request['node'])
            target = inner_reward.selection_target(head, self.inner_reward_settings is not None)
            if (request.get('reward_head') != head or decision.get('reward_head') != head
                    or request.get('selection_target') != target
                    or decision.get('selection_target') != target
                    or digest(request.get('reward_features')) != digest(features)
                    or digest(decision.get('reward_features')) != digest(features)
                    or any(action not in contextual.HEAD_ACTIONS[head] or action == 'background_pool' for action in legal)):
                raise BeliefIntegrityError('Contextual decision features/head changed')

    def _original(self, decision):
        original = self.decision(decision['decision_id'])
        if not original or original['decision_sha256'] != digest(decision):
            raise BeliefIntegrityError('Cannot observe an uncommitted or changed decision')
        return original

    def choose(self, request, compute):
        if self.tree:
            request = _json_snapshot(request)
        old = self.decision(request["decision_id"])
        if old:
            if old["request"] != request or self.tree and old['request_sha256'] != digest(request):
                raise BeliefIntegrityError("Bayesian decision inputs changed")
            return old["decision"]
        value = compute()
        if self.tree:
            value = _json_snapshot(value)
            self._validate_tree_decision(request, value)
        write_json(self._path("decisions", request["decision_id"]),
                   {"request": request, "request_sha256": digest(request),
                    "decision": value, "decision_sha256": digest(value)})
        return value

    def snapshot(self, group, actions):
        counts = {action: [0, 0] for action in actions}
        for path in sorted((self.root / "outcomes").glob("*.json")):
            result, original = self._read_outcome(path)
            decision = original["decision"]
            if decision["group"] == group and decision["action"] in counts:
                counts[decision["action"]][0 if result["success"] else 1] += 1
        return {action: posterior(*value) for action, value in counts.items()}

    def _read_outcome(self, path):
        try:
            record = read_json(path)
            result = record['outcome']
            if digest(result) != record['sha256'] or type(result['success']) is not bool:
                raise BeliefIntegrityError('Bayesian outcome receipt changed')
            if path != self._path('outcomes', result['decision_id']):
                raise BeliefIntegrityError('Duplicate or misnamed Bayesian outcome receipt')
            original = self.decision(result['decision_id'])
            if not original or original['decision_sha256'] != result['decision_sha256']:
                raise BeliefIntegrityError('Outcome has no matching immutable decision')
            if self.tree and (result.get('status') != 'completed' or result.get('bernoulli_counted') is not True):
                raise BeliefIntegrityError('Completed decision-tree outcome status changed')
            return result, original
        except (KeyError, TypeError, ValueError) as exc:
            raise BeliefIntegrityError('Malformed Bayesian outcome receipt') from exc

    def observe(self, decision, success, reason, evidence=None):
        if success is None:
            if self.tree:
                self._record_censored(decision, reason, evidence)
            return None  # Pending/censored execution is not a failure observation.
        if type(success) is not bool:
            raise ValueError("A completed outcome must be boolean")
        self._original(decision)
        outcome = {"decision_id": decision["decision_id"], "decision_sha256": digest(decision),
                   "success": success, "reason": reason, "evidence": evidence}
        if self.tree:
            if not isinstance(reason, str) or not reason:
                raise ValueError('A completed action requires a nonempty reason')
            outcome.update(status='completed', bernoulli_counted=True)
            outcome = _json_snapshot(outcome)
        path = self._path("outcomes", decision["decision_id"])
        if path.exists():
            old, _ = self._read_outcome(path)
            if digest(old) != digest(outcome):
                raise BeliefIntegrityError("Conflicting result for an already observed decision")
            return old
        write_json(path, {"outcome": outcome, "sha256": digest(outcome)})
        return outcome

    def _record_censored(self, decision, reason, evidence):
        self._original(decision)
        if not isinstance(reason, str) or not reason:
            raise ValueError('A censored action requires a nonempty reason')
        event = _json_snapshot({'decision_id': decision['decision_id'],
            'decision_sha256': digest(decision), 'status': 'censored',
            'success': None, 'bernoulli_counted': False, 'reason': reason, 'evidence': evidence})
        path = self.root / 'censored' / digest(decision['decision_id']) / (digest(event) + '.json')
        if path.exists():
            old = read_json(path)
            if old != {'event': event, 'sha256': digest(event)}:
                raise BeliefIntegrityError('Censored observation receipt changed')
        else:
            write_json(path, {'event': event, 'sha256': digest(event)})

    def record_measurement(self, decision, kind, payload):
        """A local/formal measurement is not another Bernoulli observation."""
        if not self.tree:
            raise ValueError('Structured measurements require decision_tree_version=1')
        self._original(decision)
        if kind not in MEASUREMENT_KINDS or not isinstance(payload, dict):
            raise ValueError('Measurement requires kind local/formal and an object payload')
        measurement = _json_snapshot({'decision_id': decision['decision_id'],
            'decision_sha256': digest(decision), 'kind': kind, 'payload': payload,
            'status': 'recorded', 'statistical_role': (
                'reward_evidence_not_additional_observation' if self.inner_reward_settings is not None
                else 'audit_only'), 'bernoulli_counted': False})
        path = self._path('measurements', [decision['decision_id'], kind])
        if path.exists():
            old = self._read_measurement(path, decision)
            if digest(old) != digest(measurement):
                raise BeliefIntegrityError('Conflicting measurement for an already recorded action/kind')
            return old
        write_json(path, {'measurement': measurement, 'sha256': digest(measurement)})
        return measurement

    def _read_measurement(self, path, decision):
        try:
            record = read_json(path)
            value = record['measurement']
            if (digest(value) != record['sha256']
                    or value.get('decision_id') != decision['decision_id']
                    or value.get('decision_sha256') != digest(decision)
                    or value.get('kind') not in MEASUREMENT_KINDS
                    or value.get('status') != 'recorded'
                    or value.get('statistical_role') != (
                        'reward_evidence_not_additional_observation' if self.inner_reward_settings is not None
                        else 'audit_only')
                    or value.get('bernoulli_counted') is not False
                    or not isinstance(value.get('payload'), dict)
                    or path != self._path('measurements', [decision['decision_id'], value['kind']])):
                raise BeliefIntegrityError('Structured measurement receipt changed')
            _json_snapshot(value)
            return value
        except (KeyError, TypeError, ValueError) as exc:
            raise BeliefIntegrityError('Malformed structured measurement receipt') from exc

    def status(self, decision_id, *, include_rewards=True):
        """Derived execution state; the persisted selection remains immutable."""
        original = self.decision(decision_id)
        if original is None:
            return None
        decision = original['decision']
        path = self._path('outcomes', decision_id)
        outcome = self._read_outcome(path)[0] if path.exists() else None
        censored = []
        for path in sorted((self.root / 'censored' / digest(decision_id)).glob('*.json')):
            try:
                record = read_json(path)
                event = record['event']
                if (record['sha256'] != digest(event) or path.name != digest(event) + '.json'
                        or event.get('decision_id') != decision_id
                        or event.get('decision_sha256') != original['decision_sha256']
                        or event.get('status') != 'censored' or event.get('success') is not None
                        or event.get('bernoulli_counted') is not False):
                    raise BeliefIntegrityError('Censored observation receipt changed')
                censored.append(event)
            except (KeyError, TypeError, ValueError) as exc:
                raise BeliefIntegrityError('Malformed censored observation receipt') from exc
        measurements = {}
        for kind in MEASUREMENT_KINDS:
            path = self._path('measurements', [decision_id, kind])
            if path.exists():
                measurements[kind] = self._read_measurement(path, decision)
        status = {'decision_id': decision_id, 'decision_sha256': original['decision_sha256'],
                'status': 'completed' if outcome else ('censored' if censored else 'pending'),
                'bernoulli_observations': int(outcome is not None), 'outcome': outcome,
                'censored_events': censored, 'measurements': measurements,
                'context_role': ('observed_features_and_audit_metadata' if self.contextual else
                                 'audit_only' if self.tree else 'legacy_context')}
        if self.contextual and include_rewards:
            rewards = [value for value in self._reward_records() if any(
                component.get('decision_id') == decision_id for component in value['components'])]
            status.update(reward_status='observed' if rewards else 'pending_or_censored',
                          formal_reward_observations=len(rewards), formal_rewards=rewards)
            if self.inner_reward_settings is not None:
                local = [value for value in self._local_reward_records(decision.get('reward_head'))
                         if value['decision_id'] == decision_id]
                status.update(local_reward_observations=len(local), local_rewards=local,
                              reward_status='observed' if local or rewards else 'pending_or_censored')
        return status

    def _local_reward_records(self, head=None):
        """Rebuild one local likelihood per action, including after a restart.

        Receipts already provide the transactional boundary: until both local
        measurement and terminal outcome exist there is no reward observation.
        No additional mutable counters or replay-sensitive reward writes exist.
        """
        if self.inner_reward_settings is None:
            return []
        from controller import inner_reward
        records = []
        for path in sorted((self.root / 'outcomes').glob('*.json')):
            outcome, original = self._read_outcome(path)
            decision = original['decision']
            if decision['node'] == 'outer.operator' or head is not None and decision['reward_head'] != head:
                continue
            measurement_path = self._path('measurements', [decision['decision_id'], 'local'])
            if not measurement_path.exists():
                continue
            measurement = self._read_measurement(measurement_path, decision)
            try:
                value = inner_reward.local_observation(decision, outcome, measurement)
            except (KeyError, TypeError, ValueError) as exc:
                raise BeliefIntegrityError('Invalid local reward evidence: ' + str(exc)) from exc
            if value is not None:
                records.append(value)
        return records

    def _reward_components(self, components, *, joint):
        from controller import contextual_belief as contextual
        if not isinstance(components, list) or not components:
            raise ValueError('Reward requires a nonempty component list')
        normalized, used, head = [], set(), None
        for component in components:
            if not isinstance(component, dict):
                raise ValueError('Reward component must be an object')
            weight = component.get('weight')
            if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
                raise ValueError('Reward component weights must be finite and nonnegative')
            if weight == 0:
                continue  # No feedback/credit for an unconsumed component.
            if component.get('kind') == 'background_pool':
                if not joint or 'decision' in component:
                    raise ValueError('Explicit background components are allowed only in joint Data rewards')
                context = _json_snapshot(component.get('background_context'))
                if not isinstance(context, dict):
                    raise ValueError('Background contribution requires its observed learning context')
                background_kind = component.get('background_kind', 'unspecified')
                features = contextual.features('data.background_pool', context.get('primary_failure', 'unknown'),
                                               context, background_kind=background_kind)
                component_head, action = 'data.assistance', 'background_pool'
                value = {'kind': 'background_pool', 'background_kind': background_kind,
                         'background_context': context, 'features': features}
            else:
                decision = component.get('decision')
                if not isinstance(decision, dict):
                    raise ValueError('An executed contribution requires its immutable decision')
                self._original(decision)
                decision_id = decision['decision_id']
                if decision_id in used:
                    raise ValueError('A logical action cannot occur twice in one reward likelihood')
                used.add(decision_id)
                outcome_path = self._path('outcomes', decision_id)
                if not outcome_path.exists():
                    raise BeliefIntegrityError('Pending/censored action cannot receive formal reward')
                outcome, _ = self._read_outcome(outcome_path)
                if joint and outcome['success'] is not True:
                    raise BeliefIntegrityError('Joint pool contribution requires a completed successful source')
                component_head, action = decision['reward_head'], decision['action']
                features = decision['reward_features']
                value = {'kind': 'executed_action', 'decision_id': decision_id,
                         'decision_sha256': digest(decision), 'features': features}
            if head is not None and component_head != head or joint and component_head != 'data.assistance':
                raise ValueError('Joint reward contributions must belong to the Data reward head')
            head = component_head
            value.update(action=action, weight=float(weight))
            normalized.append(value)
        if not used or not math.isclose(sum(item['weight'] for item in normalized), 1.0, rel_tol=0, abs_tol=1e-9):
            raise ValueError('Reward requires an actual consumed action and component weights summing to one')
        if not joint and (len(normalized) != 1 or normalized[0]['weight'] != 1.0):
            raise ValueError('An individual reward must have exactly one weight-one executed action')
        normalized.sort(key=lambda item: (item['kind'], item.get('decision_id', ''),
                                         item.get('background_kind', ''), digest(item['features'])))
        row = [0.0] * (len(contextual.HEAD_ACTIONS[head]) * len(contextual.FEATURE_NAMES))
        for component in normalized:
            design = contextual.design_row(head, component['action'], component['features']['values'])
            row = [current + component['weight'] * value for current, value in zip(row, design)]
        return head, normalized, row

    def _reward_records(self, head=None):
        """Validate joint rows and forbid repeated action credit even under new IDs."""
        records, used = [], set()
        for path in sorted((self.root / 'rewards').glob('*.json')):
            try:
                wrapped = read_json(path)
                value = wrapped['reward']
                if digest(value) != wrapped['sha256'] or path != self._path('rewards', value['observation_key']):
                    raise BeliefIntegrityError('Formal reward receipt changed or duplicated')
                inputs = []
                for component in value['components']:
                    if component['kind'] == 'background_pool':
                        inputs.append({'kind': 'background_pool', 'weight': component['weight'],
                                       'background_kind': component['background_kind'],
                                       'background_context': component['background_context']})
                    else:
                        original = self.decision(component['decision_id'])
                        if not original or original['decision_sha256'] != component['decision_sha256']:
                            raise BeliefIntegrityError('Reward refers to a changed or uncommitted action')
                        inputs.append({'decision': original['decision'], 'weight': component['weight']})
                actual_head, normalized, row = self._reward_components(inputs, joint=value['joint'])
                decision_ids = [item['decision_id'] for item in normalized if item['kind'] == 'executed_action']
                expected_key = [actual_head, 'joint_pool' if value['joint'] else decision_ids[0], value['observation_id']]
                if (actual_head != value['head'] or digest(normalized) != digest(value['components'])
                        or digest(row) != digest(value['design_row'])
                        or type(value['joint']) is not bool or expected_key != value['observation_key']
                        or value.get('feature_schema') != 'observed-state-failure-domain-stage-v1'
                        or value.get('target') != 'realized_formal_gain'
                        or value.get('status') != 'observed' or value.get('bernoulli_counted') is not False
                        or type(value['reward']) not in (int, float) or not math.isfinite(value['reward'])
                        or not -1 <= value['reward'] <= 1):
                    raise BeliefIntegrityError('Formal reward likelihood contract changed')
                for component in normalized:
                    if component['kind'] == 'executed_action':
                        key = (actual_head, component['decision_id'])
                        if key in used:
                            raise BeliefIntegrityError('Logical action counted in more than one formal reward likelihood')
                        used.add(key)
                records.append(value)
            except (KeyError, TypeError, ValueError) as exc:
                raise BeliefIntegrityError('Malformed formal reward receipt') from exc
        if self.inner_reward_settings is not None:
            outer_rewards = [r for r in records if r['head'] == 'outer.operator']
            for value in records:
                if value['head'] != 'outer.operator' and value['reward'] != 0:
                    self._validate_inner_formal_bonus(value['head'],
                        [c['decision_id'] for c in value['components'] if c['kind'] == 'executed_action'],
                        value['reward'], value['evidence'], joint=value['joint'], outer_rewards=outer_rewards,
                        components=value['components'])
        return [r for r in records if head is None or r['head'] == head]

    def _write_reward(self, components, observation_id, reward, evidence, *, joint):
        if not self.contextual:
            raise ValueError('Formal reward learning requires decision_tree_version=2')
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError('A stable nonempty formal reward observation_id is required')
        if type(reward) not in (int, float) or not math.isfinite(reward) or not -1 <= reward <= 1:
            raise ValueError('Realized formal gain must be finite in [-1,1]')
        head, components, row = self._reward_components(components, joint=joint)
        decision_ids = [item['decision_id'] for item in components if item['kind'] == 'executed_action']
        if self.inner_reward_settings is not None and head != 'outer.operator' and reward != 0:
            self._validate_inner_formal_bonus(head, decision_ids, reward, evidence, joint=joint, components=components)
        if not joint and reward != 0:
            outcome, _ = self._read_outcome(self._path('outcomes', decision_ids[0]))
            if outcome['success'] is not True:
                raise BeliefIntegrityError('A failed terminal action can only realize zero adopted gain')
        key = [head, 'joint_pool' if joint else decision_ids[0], observation_id]
        value = _json_snapshot({'observation_id': observation_id, 'observation_key': key,
            'head': head, 'joint': joint, 'components': components, 'design_row': row,
            'feature_schema': 'observed-state-failure-domain-stage-v1',
            'reward': float(reward), 'status': 'observed', 'bernoulli_counted': False,
            'target': 'realized_formal_gain', 'evidence': evidence,
            'attribution': 'additive_prediction_not_identified_causal_source_effect'})
        path = self._path('rewards', key)
        existing = self._reward_records()
        for record in existing:
            if record['observation_key'] == key:
                if digest(record) != digest(value):
                    raise BeliefIntegrityError('Conflicting formal reward for an existing observation')
                return record
        for record in existing:
            if record['head'] == head and any(item.get('decision_id') in decision_ids for item in record['components']):
                raise BeliefIntegrityError('Logical action already has formal reward credit')
        write_json(path, {'reward': value, 'sha256': digest(value)})
        return value

    def _validate_inner_formal_bonus(self, head, decision_ids, reward, evidence, *, joint,
                                    outer_rewards=None, components=None):
        """A bonus must follow a real accepted outer decision and its attribution."""
        if reward <= 0 or not isinstance(evidence, dict) or evidence.get('formal_accepted') is not True:
            raise BeliefIntegrityError('Inner formal bonus requires an accepted positive selection result')
        outer_id = evidence.get('outer_decision_id')
        outer = self.decision(outer_id) if isinstance(outer_id, str) else None
        if outer is None or outer['decision']['node'] != 'outer.operator':
            raise BeliefIntegrityError('Inner formal bonus has no committed outer decision')
        outer_rewards = [r for r in (self._reward_records('outer.operator') if outer_rewards is None else outer_rewards)
                         if any(c.get('decision_id') == outer_id for c in r['components'])]
        if len(outer_rewards) == 1 and outer_rewards[0]['reward'] == reward:
            formal = (outer_rewards[0].get('evidence') or {}).get('formal_measurement') or {}
        elif not outer_rewards and outer['decision']['source'].startswith('librsi_selector:'):
            # External selectors do not learn an outer reward likelihood. Their
            # committed outcome and immutable formal measurement still bind credit.
            path = self._path('measurements', [outer_id, 'formal'])
            outcome_path = self._path('outcomes', outer_id)
            if not path.exists() or not outcome_path.exists():
                raise BeliefIntegrityError('Inner formal bonus has no committed outer measurement')
            formal = self._read_measurement(path, outer['decision'])['payload']
            outcome, _ = self._read_outcome(outcome_path)
            if (outcome['success'] is not True or formal.get('formal_accepted') is not True
                    or formal.get('candidate_evaluated') is not True
                    or formal.get('applied_system_gain') != reward
                    or formal.get('measured_candidate_gain') != reward):
                raise BeliefIntegrityError('Inner formal bonus differs from the adopted outer gain')
        else:
            raise BeliefIntegrityError('Inner formal bonus differs from the adopted outer gain')
        credit = formal.get('inner_credit')
        if not isinstance(credit, dict):
            raise BeliefIntegrityError('Outer decision has no immutable inner credit binding')
        valid_local = {r['decision_id'] for r in self._local_reward_records(head) if r['reward'] == 1.0}
        if not set(decision_ids).issubset(valid_local):
            raise BeliefIntegrityError('Inner formal bonus requires verified local success')
        if not joint:
            if credit.get('selected_candidate_decision_id') != decision_ids[0]:
                raise BeliefIntegrityError('Inner formal bonus is not assigned to this selected candidate')
            if credit.get('batch_id'):
                batch = formal.get('candidate_batch') or {}
                winners = [m for m in batch.get('candidates', []) if m.get('committed')]
                if (batch.get('batch_id') != credit['batch_id'] or len(winners) != 1
                        or winners[0].get('candidate_id') != batch.get('winner_id')
                        or winners[0].get('proposal_decision_id') != decision_ids[0]
                        or winners[0].get('measured_gain') != reward
                        or winners[0].get('gate_passed') is not True
                        or digest(winners[0].get('candidate_state')) != formal.get('result_state_sha256')
                        or evidence.get('batch_candidate_id') != batch.get('winner_id')):
                    raise BeliefIntegrityError('Inner formal bonus is not the committed batch winner')
            decision = self.decision(decision_ids[0])['decision']
            path = self._path('measurements', [decision_ids[0], 'formal'])
            if not path.exists():
                raise BeliefIntegrityError('Inner formal bonus has no selected candidate measurement')
            payload = self._read_measurement(path, decision)['payload']
            if (payload.get('outer_decision_id') != outer_id or payload.get('formal_accepted') is not True
                    or payload.get('candidate_evaluated') is not True
                    or payload.get('measured_candidate_gain') != reward
                    or payload.get('attribution') != 'selected_candidate_association_not_causal_credit'):
                raise BeliefIntegrityError('Inner formal bonus does not belong to the selected candidate')
        else:
            provenance = evidence.get('provenance')
            if credit.get('data_joint_credit_sha256') != digest(provenance):
                raise BeliefIntegrityError('Data bonus differs from immutable outer consumption credit')
            if (not isinstance(provenance, dict) or provenance.get('weighting') !=
                    'one_unit_per_consumed_parent_group_shared_equally_by_its_distinct_sources'
                    or type(provenance.get('consumed_group_count')) is not int
                    or provenance['consumed_group_count'] < 1
                    or any(not isinstance(provenance.get(key), str) or len(provenance[key]) != 64
                           for key in ('pool_sha256', 'provenance_sha256', 'training_result_sha256', 'training_request_sha256'))):
                raise BeliefIntegrityError('Joint Data bonus requires actual consumed training provenance')
            def signature(component):
                return (component.get('decision_id') or 'background:' + component.get('background_kind', 'unattributed_assistance'),
                        component.get('weight'))
            if sorted(map(signature, components)) != sorted(map(signature, provenance.get('components', []))):
                raise BeliefIntegrityError('Joint Data bonus weights differ from consumed training provenance')

    def record_reward(self, decision, observation_id, reward, *, evidence=None):
        return self._write_reward([{'decision': decision, 'weight': 1.0}],
                                  observation_id, reward, evidence, joint=False)

    def record_joint_reward(self, components, observation_id, reward, *, evidence=None):
        return self._write_reward(components, observation_id, reward, evidence, joint=True)

    def freeze_reward_records(self):
        """Bind the actual likelihood rows, not merely a random seed or ID."""
        return {'version': 1, 'namespace_sha256': digest(self.namespace),
                'local': self._local_reward_records(), 'formal': self._reward_records()}

    def reward_posterior(self, head, actions, features, seed=None, frozen_snapshot=None):
        if not self.contextual:
            raise ValueError('Contextual posterior requires decision_tree_version=2')
        from controller import contextual_belief as contextual
        rows = {action: contextual.design_row(head, action, features['values']) for action in actions}
        if frozen_snapshot is not None:
            wrapped = read_json(frozen_snapshot['path'])
            snapshot = wrapped['value']
            if (wrapped['sha256'] != digest(snapshot) or digest(snapshot) != frozen_snapshot['sha256']
                    or snapshot['namespace_sha256'] != digest(self.namespace)):
                raise BeliefIntegrityError('Frozen posterior evidence changed')
            local = [r for r in snapshot['local'] if r['head'] == head]
            formal = [r for r in snapshot['formal'] if r['head'] == head]
        else:
            local, formal = self._local_reward_records(head), self._reward_records(head)
        if self.inner_reward_settings is not None and head != 'outer.operator':
            from controller import inner_reward
            return inner_reward.posterior(head, local, formal, rows, self.inner_reward_settings, seed)
        return contextual.posterior(head, formal, rows, seed)

    def learning_summary(self):
        """Read-only counts of statistical units, not claims of independent tasks."""
        from controller import contextual_belief as contextual
        rewards = self._reward_records() if self.contextual else []
        local_rewards = self._local_reward_records()
        decisions, groups = [], {}
        for path in sorted((self.root / 'decisions').glob('*.json')):
            wrapped = read_json(path)
            decision_id = wrapped['decision']['decision_id']
            if path != self._path('decisions', decision_id):
                raise BeliefIntegrityError('Duplicate or misnamed Bayesian decision receipt')
            original = self.decision(decision_id)
            decision = original['decision']
            status = self.status(decision_id)
            decisions.append({'decision_id': decision_id, 'node': decision['node'],
                              'group': decision['group'], 'action': decision['action'],
                              'status': status['status'],
                              'censored_events': len(status['censored_events']),
                              'measurements': sorted(status['measurements']),
                              'reward_head': decision.get('reward_head'),
                              'formal_reward_observations': status.get('formal_reward_observations', 0),
                              'local_reward_observations': status.get('local_reward_observations', 0)})
            key = digest([decision['group'], decision['action']])
            row = groups.setdefault(key, {'group': decision['group'], 'action': decision['action'],
                                          'successes': 0, 'failures': 0, 'censored_actions': 0})
            if status['outcome'] is not None:
                row['successes' if status['outcome']['success'] else 'failures'] += 1
            elif status['status'] == 'censored':
                row['censored_actions'] += 1
        heads = {}
        if self.contextual:
            for head, actions in contextual.HEAD_ACTIONS.items():
                selected = [value for value in rewards if value['head'] == head]
                credited = {component['decision_id'] for value in selected for component in value['components']
                            if component['kind'] == 'executed_action'}
                head_decisions = [value for value in decisions if value['reward_head'] == head]
                heads[head] = {'effective_reward_observations': len(selected),
                    'single_action_observations': sum(not value['joint'] for value in selected),
                    'joint_pool_observations': sum(value['joint'] for value in selected),
                    'credited_logical_actions': len(credited),
                    'zero_realized_gain_observations': sum(value['reward'] == 0 for value in selected),
                    'decision_count': len(head_decisions),
                    'completed_beta_outcomes': sum(value['status'] == 'completed' for value in head_decisions),
                    'censored_actions': sum(value['status'] == 'censored' for value in head_decisions),
                    'completed_actions_without_reward': sum(value['status'] == 'completed'
                        and not value['formal_reward_observations'] for value in head_decisions),
                    'background_components': sum(component['kind'] == 'background_pool'
                        for value in selected for component in value['components']),
                    'feature_schema': contextual.FEATURE_SCHEMA,
                    'parameter_count': len(actions) * len(contextual.FEATURE_NAMES),
                    'posterior_query': 'reward_posterior(head, legal_actions, frozen_decision.reward_features); '
                                       'predicted means/variances depend on the query context'}
                if self.inner_reward_settings is not None:
                    from controller import inner_reward
                    local = [value for value in local_rewards if value['head'] == head]
                    heads[head].update(local_reward_observations=len(local),
                        positive_local_reward_observations=sum(value['reward'] > 0 for value in local),
                        prediction_target=inner_reward.selection_target(head, True),
                        reward_settings=self.inner_reward_settings if head != 'outer.operator' else None,
                        effective_reward_observations_scope='formal_channel_only; local_channel_count_reported_separately')
        return {'schema_version': 1, 'decision_tree_version': self.tree_version,
                'namespace': self.namespace, 'decisions': decisions,
                'beta_groups': list(groups.values()), 'reward_heads': heads,
                'measurement_counts': {kind: sum(kind in value['measurements'] for value in decisions)
                                       for kind in MEASUREMENT_KINDS},
                'statistical_units': ('One completed logical action per Beta label and local channel; '
                    'one action or consumed joint pool per formal channel. Channels are different targets, '
                    'not independent repetitions of an experiment.' if self.inner_reward_settings else
                    'One completed logical action per Beta label; one action or joint pool per reward likelihood.'),
                'independent_task_count_claimed': False,
                'causal_source_attribution_claimed': False}
