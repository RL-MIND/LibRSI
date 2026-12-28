"""DeciCo Data for fixed ALFWorld games with replay-verified correction routes."""
from collections import defaultdict
from pathlib import Path

from librsi.api import Operator, OperatorResult
from librsi.operators.rerest_samples import readiness
from .io import digest, read, write
from .learning_samples import samples
from .baseline_reuse import failed_bootstrap_attempt


class ALFWorldDeciCo(Operator):
    kind = 'data'
    method_name = 'decico_alfworld_data'
    samples = staticmethod(samples)
    failed_bootstrap_attempt = staticmethod(failed_bootstrap_attempt)

    def __init__(self, max_tasks, max_retries):
        super().__init__()
        if type(max_tasks) is not int or max_tasks < 1 or type(max_retries) is not int or not 1 <= max_retries <= 2:
            raise ValueError('DeciCo needs a positive task budget and one or two retries')
        self.max_tasks, self.max_retries = max_tasks, max_retries

    def improve(self, context, services):
        from common import is_validation_group
        from controller import belief
        from controller.assistance_protocol import TrainingHealthRejected
        from learning.ordered_pool import load, save

        state, config = context.state, context.config
        groups = config.get('fixed_improve', {}).get('validation')
        recipe = state['recipe']
        directory = context.workdir / 'decico'
        recovery = getattr(services, 'data_recovery', None) if context.iteration == 0 else None
        pool = load(state['data_path']) if state.get('data_path') else []
        key = lambda s: digest([s['split_group'], s['messages'], s['target']])
        seen = {key(s) for s in pool}
        initial_ids = {s['sample_id'] for s in pool}
        counts = self._state.setdefault('routes', {})
        observations = []
        bootstrap = services.bootstrap_directory
        first_round = context.iteration == 0 and (services.baseline_reuse is not None or bootstrap is not None)
        buckets = defaultdict(list)
        for row in context.improve_rows:
            failure = None
            if first_round:
                attempts = config['bootstrap_samples_per_task']
                if services.baseline_reuse is not None:
                    failure = services.baseline_reuse.failed_attempt(row, attempts)
                else:
                    failure = self.failed_bootstrap_attempt(bootstrap, row, attempts, state['model'], config['seed'])
            if not first_round or failure is not None:
                buckets[row['category'], is_validation_group(row['split_group'], groups)].append((row, failure))
        for bucket in buckets.values():
            bucket.sort(key=lambda pair: digest([context.seed, context.iteration, pair[0]['task_id']]))
        targets = [bucket[i] for i in range(max(map(len, buckets.values()), default=0))
                   for _, bucket in sorted(buckets.items()) if i < len(bucket)][:self.max_tasks]
        plan = {'method': self.method_name, 'parent': state['model'],
              'max_retries': self.max_retries, 'fixed_recipe': recipe,
              'tasks': [{'task_id': row['task_id'], 'prior_failure': str(failed) if failed else None}
                        for row, failed in targets]}
        if recovery and read(directory / 'plan.json') != plan:
            raise ValueError('DeciCo recovery plan changed')
        write(directory / 'plan.json', plan)

        def add(records):
            added = 0
            for sample in records:
                identity = key(sample)
                if identity not in seen:
                    seen.add(identity)
                    pool.append(sample)
                    added += 1
            return added

        for index, (row, failed) in enumerate(targets):
            path = directory / 'correction' / row['task_id']
            seed = context.seed + 1000 * (context.iteration + 1) + 10 * index
            if failed is None:
                failed = path / 'student-initial'
                observed = services.rerest_execute(row, state, failed, seed=seed, temperature=0.7)
                if observed['resolved']:
                    add(self.samples(row, failed))
                    continue
            observed = read(failed / 'outcome.json')
            group = digest([row['category'], sorted(observed['failure_labels'])])
            actions = ['student_retry', 'temporary_harness', 'teacher']
            for retry in range(self.max_retries):
                stats = counts.setdefault(group, {})
                posterior = {action: belief.posterior(*stats.get(action, [0, 0])) for action in actions}
                action, draws = belief.sample(actions, posterior, seed + retry + 1)
                attempt = path / f'attempt-{retry + 1}'
                decision = {'task_id': row['task_id'], 'failure': str(failed), 'action': action,
                            'posterior': posterior, 'draws': draws, 'seed': seed + retry + 1}
                cached = recovery.attempt(attempt, decision) if recovery else None
                write(attempt / 'decision.json', decision)
                outcome = cached if cached is not None else services.decico_retry(row, state, attempt / 'episode', action=action,
                                                failed_episode=failed, seed=seed + retry + 1)
                added = add(self.samples(row, attempt / 'episode', failed_episode=failed)) if outcome['resolved'] else 0
                count = stats.setdefault(action, [0, 0])
                count[0 if added else 1] += 1
                result = {**decision, 'resolved': outcome['resolved'], 'new_samples': added}
                if cached is not None and read(attempt / 'result.json') != result:
                    raise ValueError('Recovered DeciCo samples or routing result changed')
                observations.append(result)
                write(attempt / 'result.json', result)
                actions.remove(action)
                if added:
                    break

        if recovery:
            recovery.finish()
        settings = config['qualification_settings']
        qualification = {**settings, 'min_domains': 1, 'min_failure_types': 0}
        ready = readiness(pool, initial_ids, {'qualification': qualification,
                                             'data_training': {'min_new_verified_train_samples': 1},
                                             'validation_groups': groups})
        pool_path = directory / 'pool.jsonl'
        if recovery and recovery.training_pending and load(pool_path) != pool:
            raise ValueError('Recovered training pool differs from saved verified samples')
        save(pool_path, pool)
        info = {'method': self.method_name, 'routing': 'failure_group_beta_thompson',
                'readiness': ready, 'new_samples': len(pool) - len(initial_ids), 'observations': observations,
                'pool': str(pool_path)}
        write(directory / 'summary.json', info)
        if not ready['ready']:
            return OperatorResult(metadata=info, reason='insufficient_new_verified_data')
        candidate = {**state, 'data_path': str(pool_path.resolve()), 'data_version': state['data_version'] + 1}
        try:
            trained, training = services.train(candidate, candidate['data_path'], directory / 'training',
                role='student', recipe=recipe, settings=settings)
        except TrainingHealthRejected as exc:
            return OperatorResult(metadata={**info, 'training_rejection': exc.health}, reason='training_health_rejected')
        return OperatorResult(trained, {**info, 'training': training})
