"""Composition, durable plugin events, and the bridge to the shared formal gate."""
import copy
from dataclasses import asdict, replace
from pathlib import Path
from .api import Availability, OperatorResult
from .config import composition
from .registry import build, BUILTINS
from .services import Services


class OperatorDeclined(Exception):
    def __init__(self, result):
        super().__init__(result.reason or 'no_candidate')
        self.result = result


class Components:
    def __init__(self, config, output):
        from common import read_json, write_json
        self.spec = composition(config)
        self.output = Path(output)
        self.objects = {'selector': build(self.spec['selector'], 'selector'),
                        **{k: build(v, k) for k, v in self.spec['operators'].items()}}
        self.path = self.output / 'module-state.json'
        self.doc = read_json(self.path) if self.path.exists() else {
            'composition': self.spec, 'states': {}, 'events': {}}
        if self.doc['composition'] != self.spec:
            raise ValueError('Module composition changed; start a new run')
        for slot, obj in self.objects.items():
            obj.load_state_dict(self.doc['states'].get(slot, {}))
        write_json(self.output / 'components.json', self.spec)

    def native(self, slot):
        cls = type(self.objects[slot])
        target = cls.__module__ + ':' + cls.__qualname__
        return target == BUILTINS['decico' if slot == 'selector' else 'decico_' + slot]

    def public_context(self, c):
        return replace(c, state=copy.deepcopy(c.state), diagnosis=copy.deepcopy(c.diagnosis),
                       config=copy.deepcopy(c.config), history=copy.deepcopy(c.history),
                       improve_rows=copy.deepcopy(c.improve_rows),
                       qualification=copy.deepcopy(c.qualification),
                       model_qualification=copy.deepcopy(c.model_qualification), _legacy={})

    def event(self, slot, event_id, request, invoke):
        from common import digest, write_json
        from infra import InspectionRequired
        key = slot + ':' + event_id
        identity = digest(request)
        event = self.doc['events'].get(key)
        if event:
            from modeling.generation_failure import plugin_replay
            if event['request'] != identity:
                raise InspectionRequired('Changed plugin event: ' + key)
            if event['status'] == 'complete':return copy.deepcopy(event['result'])
            if not plugin_replay(self.output, key, event):
                raise InspectionRequired('Uncertain plugin event: ' + key)
        self.doc['events'][key] = {'status': 'started', 'request': identity}
        write_json(self.path, self.doc)
        try:
            result = invoke()
        except InspectionRequired:
            raise
        except Exception as exc:
            raise InspectionRequired('Plugin event failed; inspect before resuming: ' + key) from exc
        # State and event result commit in one atomic document. A crash during
        # plugin execution requires inspection; external effects are not repeated.
        self.doc['states'][slot] = self.objects[slot].state_dict()
        self.doc['events'][key].update(status='complete', result=result)
        write_json(self.path, self.doc)
        return copy.deepcopy(result)

    def availability(self, c, configured):
        result = {}
        for slot in configured:
            obj = self.objects[slot]
            before = obj.state_dict()
            available = obj.available(c if self.native(slot) else self.public_context(c))
            if not isinstance(available, Availability) or type(available.available) is not bool:
                raise ValueError('available() must return Availability')
            if before != obj.state_dict():
                raise ValueError('available() must not mutate module state')
            result[slot] = {**available.metadata, 'available': available.available, 'reason': available.reason}
        return result

    def eligible(self, c, feasibility):
        selector = self.objects['selector']
        before = selector.state_dict()
        planned = selector.planned_operator(self.public_context(c))
        if before != selector.state_dict():
            raise ValueError('planned_operator() must not mutate selector state')
        if planned is not None:
            if planned not in feasibility:
                raise ValueError('Scheduled operator is not configured: ' + str(planned))
            return [planned]
        return [slot for slot, item in feasibility.items() if item['available']]

    def select(self, c, available):
        from common import write_json
        from controller import decision_router
        obj = self.objects['selector']
        if self.native('selector'):
            return obj.select(c, available)
        action = self.event('selector', f'select-{c.iteration}',
            {'state': c.state, 'diagnosis': c.diagnosis, 'history': c.history,
             'available': available, 'seed': c.seed},
            lambda: obj.select(self.public_context(c), list(available)))
        if action not in available:
            raise ValueError('Selector returned an unavailable operator: ' + str(action))
        receipt = {'operator': action, 'source': self.spec['selector']['name'],
                   'eligible': available, 'feasibility': c.config.get('_operator_feasibility', {})}
        if decision_router.enabled(c.config):
            # Preserve lineage for DeciCo inner operators without selecting twice.
            receipt['bayes_decision'] = decision_router.choose(c.config, c._legacy['run_root'],
                decision_id=f'outer-{c.iteration:06d}', node='outer.operator',
                counts=c.diagnosis.get('counts', {}), legal_actions=[action], seed=c.seed,
                forced_reason='librsi_selector:' + self.spec['selector']['name'],
                context={'eligible_before_guards': available,
                         'learning_context': c.config.get('_bayesian_runtime_context', {}),
                         'observed_context': c.config.get('_bayesian_observed_context')})
        write_json(c.workdir / 'controller.json', receipt)
        return action

    def improve(self, slot, c):
        from common import digest
        from infra import InspectionRequired
        from controller.state_assets import fingerprint
        obj = self.objects[slot]
        planned = self.objects['selector'].planned_operator(self.public_context(c))
        if planned is not None and planned != slot:
            raise InspectionRequired('Dispatch differs from the fixed iteration schedule')
        unavailable = None
        if planned is not None:
            availability = self.availability(c, [slot])[slot]
            if not availability['available']:
                unavailable = OperatorResult(reason=availability['reason'], metadata={
                    'scheduled_but_unavailable': True, 'availability': availability})
        if self.native(slot):
            if unavailable is not None:
                raise OperatorDeclined(unavailable)
            return obj.improve(c, Services(c))
        before = fingerprint(c.state)
        def invoke():
            try:
                result = (unavailable if unavailable is not None else
                          obj.improve(self.public_context(c), Services(c)))
            except Exception as exc:
                # Do not turn unknown plugin side effects into a completed failure.
                raise InspectionRequired('Plugin execution interrupted; inspect its event journal') from exc
            if not isinstance(result, OperatorResult):
                raise InspectionRequired('Plugin must return OperatorResult')
            if before != fingerprint(c.state):
                raise InspectionRequired('Plugin mutated accepted parent assets')
            if result.candidate is not None:
                validate_candidate(slot, c.state, result.candidate)
                from common import read_json, read_jsonl
                from harness.manager import validate_artifact
                validate_artifact(read_json(Path(result.candidate['harness']) / 'artifact.json'))
                if slot == 'data' and result.candidate.get('data_path'):
                    from learning.trajectories import validate_pool
                    validate_pool(read_jsonl(result.candidate['data_path']), c.improve_rows)
            if set(result.metadata) & {'nested', 'candidate_batch', 'bayes_decision'}:
                raise InspectionRequired('Plugin metadata cannot impersonate DeciCo receipts')
            return {'result': asdict(result), 'assets': fingerprint(result.candidate)
                    if result.candidate is not None else None}
        saved = self.event(slot, f'improve-{c.iteration}',
                           {'parent': c.state, 'assets': before, 'diagnosis': c.diagnosis,
                            'config': c.config, 'improve': digest(c.improve_rows)}, invoke)
        result = OperatorResult(**saved['result'])
        if result.candidate is not None and fingerprint(result.candidate) != saved['assets']:
            raise InspectionRequired('Cached plugin candidate assets changed')
        if result.candidate is None:
            raise OperatorDeclined(result)
        return result

    def observe(self, record):
        for slot in ('selector', record['operator']):
            if self.native(slot):
                continue
            self.event(slot, f'observe-{record["iteration"]}', record,
                       lambda slot=slot: self.objects[slot].observe(copy.deepcopy(record)))


def validate_candidate(slot, parent, candidate):
    if not isinstance(candidate, dict) or not {'model', 'harness', 'recipe', 'data_version'} <= set(candidate):
        raise ValueError('Candidate must retain the complete parent state schema')
    allowed = {'harness': {'harness'}, 'model': {'model', 'adapter_path', 'recipe'},
               'data': {'model', 'adapter_path', 'recipe', 'data_path', 'data_version'}}[slot]
    changed = {k for k in set(parent) | set(candidate) if parent.get(k) != candidate.get(k)}
    if changed - allowed:
        raise ValueError(f'{slot} changed protected state fields: {sorted(changed - allowed)}')
    if not changed:
        raise ValueError('Candidate does not change the parent state')
