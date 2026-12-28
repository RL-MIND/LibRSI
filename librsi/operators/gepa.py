"""Official GEPA / GEPA+Merge search over effective BFCL prompt components.

GEPA owns its local search. LibRSI owns the outer selector and acceptance gate.
All search data, including GEPA's validation set, comes from Improve.
"""
import copy
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import random

from librsi.api import Availability, Operator, OperatorResult
from librsi.operators.gepa_components import COMPONENTS, CONTRACTS, PromptComponents
from librsi.operators.gepa_search import SearchJournal, optimize_with_merge

GEPA_VERSION = '0.1.4'
def require_gepa():
    try:
        installed = version('gepa')
    except PackageNotFoundError as exc:
        raise RuntimeError('GEPA requires: python -m pip install -r requirements-gepa.txt') from exc
    if installed != GEPA_VERSION:
        raise RuntimeError(f'GEPA version must be {GEPA_VERSION}, found {installed}')
    import gepa
    return gepa


def split_improve(rows, seed, train_size, val_size, domain='bfcl'):
    """Partition whole dependency groups before limiting the number of examples."""
    from common import require_role
    groups, identities = {}, set()
    for row in rows:
        require_role(row, 'improve')
        if row.get('domain') != domain or not row.get('split_group'):
            raise ValueError(f'GEPA requires {domain.upper()} Improve rows with split_group')
        identity = (row['domain'], str(row['task_id']))
        if identity in identities:
            raise ValueError('Duplicate Improve task identity')
        identities.add(identity)
        groups.setdefault(row['split_group'], []).append(row)
    keys = sorted(groups)
    if len(keys) < 2:
        return [], []
    random.Random(seed).shuffle(keys)
    count = max(1, min(len(keys) - 1, round(len(keys) * val_size / (train_size + val_size))))
    def flatten(selected, limit):
        return [copy.deepcopy(row) for key in selected
                for row in sorted(groups[key], key=lambda r: str(r['task_id']))][:limit]
    return flatten(keys[count:], train_size), flatten(keys[:count], val_size)


class HarnessAdapter:
    """Duck-typed GEPAAdapter: real runner scores and saved execution traces."""
    propose_new_texts = None
    codec_class = PromptComponents
    execution_model = 'Prompt segments of the same BFCL agent, not separate LLM calls.'

    def __init__(self, context, services, directory, metric_budget, trace_chars,
                 components=('instructions_extra',)):
        self.context, self.services, self.directory = context, services, Path(directory)
        self.codec = self.codec_class(services.read_harness(context.state), components, context.improve_rows)
        self.metric_budget, self.trace_chars = metric_budget, trace_chars
        self.metric_calls = self.executed_tasks = self.evaluations = self.reflections = 0
        self.invalid_candidates = 0

    @property
    def seed_candidate(self):
        return copy.deepcopy(self.codec.seed)

    def materialize(self, candidate):
        artifact = self.codec.artifact_for(candidate)
        if artifact == self.codec.artifact:
            return copy.deepcopy(self.context.state)
        path = self.services.save_harness(artifact, self.directory / 'harnesses')
        return {**self.context.state, 'harness': str(path)}

    def evaluate(self, batch, candidate, capture_traces=False):
        from common import read_json, write_json
        from controller.call_meter import phase
        from gepa.core.adapter import EvaluationBatch
        from infra import InfraError
        if self.metric_calls + len(batch) > self.metric_budget:
            raise RuntimeError('GEPA exceeded the reserved metric budget')
        self.metric_calls += len(batch)
        directory = self.directory / 'evaluations' / f'{self.evaluations:04d}'
        self.evaluations += 1
        try:
            state = self.materialize(candidate)
        except ValueError as exc:
            # An invalid text mutation is a local search failure, never an infra failure.
            self.invalid_candidates += 1
            outputs = [{'invalid_harness': str(exc)} for _ in batch]
            trajectories = [{'Inputs': self.inputs(row), 'Generated Outputs': '',
                             'Feedback': str(exc)} for row in batch]
            write_json(directory / 'invalid-harness.json', {'candidate': candidate, 'reason': str(exc)})
            return EvaluationBatch(outputs, [0.0] * len(batch), trajectories if capture_traces else None)
        # Official epoch padding / merge sampling can repeat a task ID. Execute
        # unique rows once, then restore scores and traces in the requested order.
        # Metric budget counts requested scores; executed_tasks counts real runs.
        unique = {}
        from common import digest
        for row in batch:
            key = (row['domain'], str(row['task_id']))
            if key in unique and digest(unique[key]) != digest(row):
                raise ValueError('Conflicting rows for the same GEPA task identity')
            unique[key] = row
        with phase('gepa-evaluation'):
            summary = self.services.evaluate_improve(state, directory, rows=list(unique.values()))
        results = summary.get('results', [])
        by_id = {(r['domain'], str(r['task_id'])): r for r in results}
        expected = {(r['domain'], str(r['task_id'])) for r in batch}
        if (summary.get('complete') is not True or len(results) != len(unique)
                or len(by_id) != len(results) or set(by_id) != expected):
            raise InfraError('GEPA evaluation is incomplete or misaligned; no quality verdict')
        outputs, scores, trajectories = [], [], []
        for row in batch:
            result = by_id[(row['domain'], str(row['task_id']))]
            if (result.get('error') or result.get('execution_status') == 'not_started'
                    or type(result.get('resolved')) is not bool):
                raise InfraError('GEPA received an unscored execution; no quality verdict')
            outputs.append(result)
            scores.append(float(result['resolved']))
            if capture_traces:
                episode = Path(result['episode_dir'])
                trace = self.execution_trace(episode)
                trajectories.append({
                    'Inputs': self.inputs(row),
                    'Generated Outputs': self.bounded(trace),
                    'Feedback': self.bounded({'score': float(result['resolved']), 'resolved': result['resolved'],
                        'failure_labels': result.get('failure_labels', []),
                        'detail': result.get('detail', {})})})
        self.executed_tasks += len(unique)
        return EvaluationBatch(outputs, scores, trajectories if capture_traces else None)

    def execution_trace(self, episode):
        from common import read_json
        trace = {}
        for name in ('multi-turn-generation.json', 'static-generation.json', 'partial-trajectory.json'):
            if (episode / name).is_file():
                trace = read_json(episode / name)
                break
        if (episode / 'runtime-checks.json').is_file():
            trace = {'execution': trace, 'repair_attempts': read_json(episode / 'runtime-checks.json')}
        return trace

    @staticmethod
    def inputs(row):
        # Reference calls / simulator answers are never inserted into student prompts.
        return {key: copy.deepcopy(row[key]) for key in ('messages', 'tools', 'category') if key in row}

    def bounded(self, value):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        return text if self.trace_chars is None or len(text) <= self.trace_chars else text[:self.trace_chars] + '\n[truncated]'

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        if eval_batch.trajectories is None:
            raise ValueError('GEPA reflection requires captured execution traces')
        return {name: [{**copy.deepcopy(trace), 'Component': {
            'name': name, 'contract': CONTRACTS[name],
            'known_tool_names': self.codec.known_tools if name == 'tool_notes' else [],
            'other_components': {k: v for k, v in candidate.items() if k != name},
            'execution_model': self.execution_model}}
            for trace in eval_batch.trajectories] for name in components_to_update}


class GEPAHarness(Operator):
    kind = 'harness'
    domain = 'bfcl'
    adapter_class = HarnessAdapter

    version = '2'

    def __init__(self, max_metric_calls=1024, train_size=128, val_size=64,
                 reflection_minibatch_size=3, reflection_temperature=0.7,
                 trace_chars=None, components=None, use_merge=False,
                 max_merge_invocations=5, merge_val_overlap_floor=5,
                 candidate_selection_strategy='pareto', skip_perfect_score=True):
        super().__init__()
        values = dict(max_metric_calls=max_metric_calls, train_size=train_size, val_size=val_size,
                      reflection_minibatch_size=reflection_minibatch_size,
                      max_merge_invocations=max_merge_invocations, merge_val_overlap_floor=merge_val_overlap_floor)
        if any(type(value) is not int or value < 1 for value in values.values()):
            raise ValueError('GEPA sizes and budgets must be positive integers')
        if reflection_minibatch_size > train_size:
            raise ValueError('GEPA minibatch cannot exceed train_size')
        if max_metric_calls < 2 * (val_size + reflection_minibatch_size):
            raise ValueError('GEPA budget must cover initial validation and one full mutation round')
        if use_merge and max_metric_calls < 2 * val_size + 5:
            raise ValueError('GEPA budget must cover initial validation and a full merge round')
        if trace_chars is not None and (type(trace_chars) is not int or trace_chars < 1):
            raise ValueError('trace_chars must be null (full traces) or a positive integer')
        if type(use_merge) is not bool or type(skip_perfect_score) is not bool:
            raise ValueError('GEPA switches must be boolean')
        components = list(COMPONENTS) if components is None else components
        if (not isinstance(components, list) or not components
                or any(not isinstance(name, str) or name not in COMPONENTS for name in components)
                or len(set(components)) != len(components)):
            raise ValueError('GEPA components must be a nonempty, unique list of supported prompt components')
        if use_merge and len(components) < 2:
            raise ValueError('System-aware merge requires at least two prompt components')
        if use_merge and val_size < merge_val_overlap_floor:
            raise ValueError('GEPA val_size is smaller than merge_val_overlap_floor')
        if candidate_selection_strategy not in ('pareto', 'current_best'):
            raise ValueError('GEPA candidate_selection_strategy must be pareto or current_best')
        if (type(reflection_temperature) not in (float, int)
                or not 0 <= reflection_temperature <= 2):
            raise ValueError('GEPA reflection_temperature must be in [0, 2]')
        self.params = {**values, 'reflection_temperature': reflection_temperature, 'trace_chars': trace_chars,
            'components': list(components), 'use_merge': use_merge,
            'candidate_selection_strategy': candidate_selection_strategy, 'skip_perfect_score': skip_perfect_score}

    def available(self, context):
        require_gepa()
        train, val = self.split_rows(context)
        return Availability(bool(train and val), 'ready' if train and val else 'need_two_improve_groups')

    def split_rows(self, context):
        from librsi.operator_v1.protocol import enabled, harness_split
        if enabled(context.config):
            return harness_split(context.improve_rows, self.domain, 'gepa', context.iteration)
        return split_improve(context.improve_rows, context.seed,
                             self.params['train_size'], self.params['val_size'])

    def improve(self, context, services):
        from common import digest, write_json
        engine = require_gepa()
        p = self.params
        train, val = self.split_rows(context)
        if not train or not val:
            return OperatorResult(reason='need_two_improve_groups')
        directory = context.workdir / 'gepa'
        adapter = self.adapter_class(context, services, directory, p['max_metric_calls'], p['trace_chars'], p['components'])
        journal = SearchJournal(directory)
        batch_size = min(len(train), p['reflection_minibatch_size'])
        # GEPA checks stop conditions between iterations. Reserve the entire worst
        # case round: old minibatch + new minibatch + full local validation.
        # A merge iteration evaluates at most 5 validation samples then the full
        # validation set; merge and mutation are mutually exclusive iterations.
        round_budget = max(2 * batch_size + len(val), len(val) + 5 if p['use_merge'] else 0)
        write_json(directory / 'search-contract.json', {
            'gepa_version': GEPA_VERSION, 'adapter_version': self.version, 'params': p,
            'seed_candidate': adapter.seed_candidate, 'reflection_templates': adapter.codec.reflection_templates(),
            'module_selector': 'round_robin', 'frontier_type': 'instance',
            'acceptance_criterion': 'strict_improvement', 'batch_sampler': 'epoch_shuffled',
            'effective_batch_size': batch_size, 'reserved_round_budget': round_budget,
            'actual_train_size': len(train), 'actual_val_size': len(val),
            'merge_eligible_by_val_size': len(val) >= p['merge_val_overlap_floor'],
            'implementation': 'official_core_with_merge_compatibility' if p['use_merge'] else 'gepa.optimize'})
        write_json(directory / 'split.json', {'source': 'improve', 'seed': context.seed,
            'train': [{'task_id': r['task_id'], 'group': r['split_group']} for r in train],
            'validation': [{'task_id': r['task_id'], 'group': r['split_group']} for r in val],
            'train_sha256': digest(train), 'validation_sha256': digest(val)})
        def reflect(prompt):
            index = adapter.reflections
            adapter.reflections += 1
            return services.reflect(prompt, directory / 'reflections' / f'{index:04d}',
                temperature=p['reflection_temperature'], seed=context.seed + index)
        from librsi.operator_v1.protocol import enabled as operator_v1_enabled
        unified = operator_v1_enabled(context.config)
        optimize = optimize_with_merge if p['use_merge'] or unified else engine.optimize
        extra = {}
        if unified:
            from librsi.operator_v1.runtime import OrderedTriples
            extra['batch_sampler'] = OrderedTriples()
        result = optimize(
            **extra,
            seed_candidate=adapter.seed_candidate, trainset=train, valset=val, adapter=adapter,
            reflection_lm=reflect, reflection_prompt_template=adapter.codec.reflection_templates(),
            candidate_selection_strategy=p['candidate_selection_strategy'], module_selector='round_robin',
            frontier_type='instance', reflection_minibatch_size=batch_size,
            skip_perfect_score=p['skip_perfect_score'], acceptance_criterion='strict_improvement',
            max_metric_calls=p['max_metric_calls'], use_merge=p['use_merge'],
            max_merge_invocations=p['max_merge_invocations'], merge_val_overlap_floor=p['merge_val_overlap_floor'],
            callbacks=[journal],
            stop_callbacks=lambda state: adapter.metric_calls + round_budget > p['max_metric_calls'],
            seed=context.seed, run_dir=str(directory / 'search'), raise_on_exception=True,
            display_progress_bar=False, use_cloudpickle=False)
        write_json(directory / 'result.json', result.to_dict())
        metadata = {'suboperator': 'gepa_prompt_search', 'method': 'gepa', 'gepa_version': GEPA_VERSION,
            'adapter_version': self.version, 'variant': 'gepa_merge' if p['use_merge'] else 'gepa',
            'params': p, 'metric_calls': adapter.metric_calls, 'executed_tasks': adapter.executed_tasks,
            'reflection_calls': adapter.reflections, 'candidates': result.num_candidates,
            'invalid_candidate_evaluations': adapter.invalid_candidates,
            'merge_attempts': journal.merge_attempts, 'merge_accepted': journal.merge_accepted,
            'component_updates': journal.component_updates,
            'best_idx': result.best_idx, 'local_validation_score': result.val_aggregate_scores[result.best_idx],
            'evidence_dir': str(directory), 'validation_scope': 'improve_only',
            'optimized_components': p['components']}
        write_json(directory / 'summary.json', metadata)
        best = adapter.materialize(result.best_candidate)
        if best == context.state:
            return OperatorResult(metadata=metadata, reason='gepa_retained_parent')
        return OperatorResult(best, metadata)
