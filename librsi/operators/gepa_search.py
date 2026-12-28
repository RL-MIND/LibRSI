"""GEPA instrumentation and narrow compatibility fixes for its pinned release."""
import copy
from pathlib import Path


class SearchJournal:
    """Observational callbacks: never alter the optimizer's scores or candidates."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.events = []
        self.merge_attempts = self.merge_accepted = 0
        self.component_updates = {}

    def record(self, kind, event):
        from common import write_json
        self.events.append({'event': kind, **copy.deepcopy(event)})
        write_json(self.directory / 'search-events.json', self.events)

    def on_candidate_selected(self, event):
        self.record('candidate_selected', event)

    def on_proposal_start(self, event):
        components = event['components']
        for name in components:
            self.component_updates[name] = self.component_updates.get(name, 0) + 1
        self.record('mutation_started', {'iteration': event['iteration'], 'components': components})

    def on_candidate_accepted(self, event):
        self.record('candidate_accepted', event)

    def on_candidate_rejected(self, event):
        self.record('candidate_rejected', event)

    def on_merge_attempted(self, event):
        self.merge_attempts += 1
        self.record('merge_attempted', event)

    def on_merge_accepted(self, event):
        self.merge_accepted += 1
        self.record('merge_accepted', event)

    def on_merge_rejected(self, event):
        self.record('merge_rejected', event)

    def on_iteration_end(self, event):
        state = event['state']
        self.record('iteration_end', {'iteration': event['iteration'],
            'accepted': event['proposal_accepted'], 'metric_calls': state.total_num_evals,
            'candidate_scores': list(state.program_full_scores_val_set)})


class ZeroSafeRandom:
    """Delegate the RNG, using a uniform tie-break when all ancestor weights are 0."""
    def __init__(self, rng):
        self.rng = rng
        self.zero_weight_fallbacks = 0

    def __getattr__(self, name):
        return getattr(self.rng, name)

    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        if weights is not None and weights and all(weight == 0 for weight in weights):
            self.zero_weight_fallbacks += 1
            weights = None
        return self.rng.choices(population, weights, cum_weights=cum_weights, k=k)


def merge_proposer_class():
    from gepa.proposer.merge import MergeProposer

    class BoundedMergeProposer(MergeProposer):
        """0.1.4 counts only accepted merges; bound *evaluated attempts* as configured."""
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.rng = ZeroSafeRandom(self.rng)
            self.attempted = 0

        def propose(self, state):
            if self.attempted >= self.max_merge_invocations:
                return None
            proposal = super().propose(state)
            if proposal is not None:
                self.attempted += 1
            return proposal

    return BoundedMergeProposer


def optimize_with_merge(**kwargs):
    """Assemble the official 0.1.4 engine with a bounded, zero-safe MergeProposer.

    Mirrors the fixed adapter-only path in gepa.api.optimize. All search,
    reflection, Pareto selection, validation and crossover remain upstream code.
    No package files or process-global classes are patched.
    """
    import random
    from gepa.core.data_loader import ensure_loader
    from gepa.core.engine import GEPAEngine
    from gepa.core.result import GEPAResult
    from gepa.logging.experiment_tracker import create_experiment_tracker
    from gepa.logging.logger import Logger
    from gepa.proposer.reflective_mutation.reflective_mutation import ReflectiveMutationProposer
    from gepa.strategies.acceptance import StrictImprovementAcceptance
    from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
    from gepa.strategies.candidate_selector import ParetoCandidateSelector, CurrentBestCandidateSelector
    from gepa.strategies.component_selector import RoundRobinReflectionComponentSelector
    from gepa.strategies.eval_policy import FullEvaluationPolicy
    from gepa.utils.stop_condition import CompositeStopper, FileStopper, MaxMetricCallsStopper

    k = kwargs
    directory = Path(k['run_dir']); directory.mkdir(parents=True, exist_ok=True)
    logger, tracker = Logger(str(directory/'run_log.txt')), create_experiment_tracker()
    rng = random.Random(k['seed'])
    train, val = ensure_loader(k['trainset']), ensure_loader(k['valset'])
    adapter = k['adapter']
    selector = (ParetoCandidateSelector(rng) if k['candidate_selection_strategy'] == 'pareto'
                else CurrentBestCandidateSelector())
    proposer = ReflectiveMutationProposer(
        logger=logger, trainset=train, adapter=adapter, candidate_selector=selector,
        module_selector=RoundRobinReflectionComponentSelector(),
        batch_sampler=k.get('batch_sampler') or EpochShuffledBatchSampler(k['reflection_minibatch_size'], rng),
        perfect_score=1.0, skip_perfect_score=k['skip_perfect_score'], experiment_tracker=tracker,
        reflection_lm=k['reflection_lm'], reflection_prompt_template=k['reflection_prompt_template'],
        callbacks=k['callbacks'])
    def evaluate(rows, candidate):
        batch = adapter.evaluate(rows, candidate, capture_traces=False)
        return batch.outputs, batch.scores, batch.objective_scores
    merge = merge_proposer_class()(
        logger=logger, valset=val, evaluator=evaluate, use_merge=k.get('use_merge',True),
        max_merge_invocations=k['max_merge_invocations'], val_overlap_floor=k['merge_val_overlap_floor'],
        rng=rng, callbacks=k['callbacks'])
    engine = GEPAEngine(
        adapter=adapter, run_dir=str(directory), valset=val, seed_candidate=k['seed_candidate'],
        perfect_score=1.0, seed=k['seed'], reflective_proposer=proposer, merge_proposer=merge,
        frontier_type='instance', logger=logger, experiment_tracker=tracker, callbacks=k['callbacks'],
        track_best_outputs=True, display_progress_bar=False, raise_on_exception=True, use_cloudpickle=False,
        stop_callback=CompositeStopper(k['stop_callbacks'], MaxMetricCallsStopper(k['max_metric_calls']),
                                      FileStopper(str(directory/'gepa.stop'))),
        val_evaluation_policy=FullEvaluationPolicy(), acceptance_criterion=StrictImprovementAcceptance())
    with tracker, logger:
        state = engine.run()
    from common import write_json
    write_json(directory/'compatibility.json', {'upstream_version': '0.1.4',
        'zero_weight_ancestor_fallbacks': merge.rng.zero_weight_fallbacks,
        'evaluated_merge_attempts': merge.attempted, 'merge_attempt_limit': k['max_merge_invocations']})
    return GEPAResult.from_state(state, run_dir=str(directory), seed=k['seed'])
