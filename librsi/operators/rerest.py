"""Re-ReST Data-RSI: train Reflector first, then train the task Student."""
import copy
import math
from pathlib import Path

from librsi.api import Operator, OperatorResult, Availability
from .rerest_samples import samples, readiness


class ReReSTData(Operator):
    kind = 'data'
    version = '1'
    domain = 'bfcl'
    samples = staticmethod(samples)

    @staticmethod
    def validate_pool(records, rows):
        from learning.trajectories import validate_pool
        return validate_pool(records, rows)

    @staticmethod
    def training_config(context, settings, *, role):
        from .rerest_services import training_config
        return training_config(context, settings, role=role)

    @staticmethod
    def reflector_base_model(context):
        from common import BASE_MODEL_NAME
        return BASE_MODEL_NAME

    def __init__(self, samples_per_task=3, max_tasks=256, temperature=0.7,
                 reflector_training=None, student_training=None):
        super().__init__()
        if type(samples_per_task) is not int or not 2 <= samples_per_task <= 16:
            raise ValueError('samples_per_task must be between 2 and 16')
        if type(max_tasks) is not int or max_tasks < 2:
            raise ValueError('max_tasks must be at least 2')
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 < temperature <= 2:
            raise ValueError('temperature must be finite and in (0, 2]')
        self.k, self.max_tasks, self.temperature = samples_per_task, max_tasks, temperature
        self.settings = {}
        defaults = {'epochs': 1, 'learning_rate': 0.0001, 'effective_batch_size': 8,
                    'min_samples': 8, 'min_tasks': 2}
        for role, override in [('reflector', reflector_training), ('student', student_training)]:
            if override is not None and (not isinstance(override, dict) or set(override) - set(defaults)):
                raise ValueError('Unknown Re-ReST training settings')
            settings = {**defaults, **(override or {})}
            for key, value in settings.items():
                if key == 'learning_rate':
                    if type(value) not in (float, int) or not math.isfinite(value) or not 0 < value <= 0.01:
                        raise ValueError('Invalid learning_rate')
                elif type(value) is not int or value < 1:
                    raise ValueError('Training counts must be positive integers')
            self.settings[role] = settings

    def available(self, c):
        from common import is_validation_group
        rows = c.improve_rows
        if not rows or any(r.get('domain') != self.domain or r.get('split_role') != 'improve' for r in rows):
            return Availability(False, f'rerest_requires_{self.domain}_improve')
        if len({is_validation_group(r['split_group']) for r in rows}) < 2:
            return Availability(False, 'rerest_requires_train_and_validation_groups')
        return Availability(True, metadata={'trains': ['reflector', 'student'],
                                            'teacher_required': False})

    def _rows(self, c):
        from common import digest, is_validation_group
        # Round-robin category/holdout strata; retain original group identities.
        buckets = {}
        for row in sorted(c.improve_rows, key=lambda r: digest([c.seed, c.iteration, r['task_id']])):
            buckets.setdefault((is_validation_group(row['split_group']), row['category']), []).append(row)
        result = []
        while buckets and len(result) < self.max_tasks:
            for key in list(sorted(buckets)):
                result.append(buckets[key].pop(0))
                if not buckets[key]:
                    del buckets[key]
                if len(result) == self.max_tasks:
                    break
        return result

    def improve(self, c, services):
        from librsi.operator_v1.protocol import enabled as operator_v1_enabled
        if operator_v1_enabled(c.config):
            from librsi.operator_v1.data_driver import bind, run
            bind(self,c,services)
            return run(self,c,services)
        from common import BASE_MODEL_NAME, digest, file_sha256, read_json, write_json
        from learning.ordered_pool import load, save
        from modeling.initialization import adapter_identity
        if not self.available(c).available:
            return OperatorResult(reason=self.available(c).reason)
        root = c.workdir / 'rerest'
        rows = self._rows(c)
        meta = {'method': 'Re-ReST', 'adapter_version': self.version, 'tasks': len(rows),
                'samples_per_task': self.k, 'sampled_episodes': 0, 'bootstrap_episodes': 0,
                'trained_reflector_episodes': 0, 'trained_reflector_successes': 0,
                'separate_training': True, 'teacher_calls': 0}
        self._state.setdefault('base_student', c.config.get('student', {'name': BASE_MODEL_NAME}))
        if self._state['base_student'] != c.config.get('student', {'name': BASE_MODEL_NAME}):
            raise ValueError('Re-ReST base Student identity changed')
        previous = self._state.get('reflector')
        if previous:
            if adapter_identity(previous['state']['adapter_path']) != previous['adapter_sha256']:
                raise ValueError('Reflector checkpoint changed')
            if file_sha256(previous['pool']) != previous['pool_sha256']:
                raise ValueError('Reflector pool changed')
            reflector = copy.deepcopy(previous['state'])
            reflector['harness'] = c.state['harness']
            reflector_samples = load(previous['pool'])
        else:
            reflector = {**copy.deepcopy(c.state), 'model': self.reflector_base_model(c),
                         'data_path': None, 'adapter_path': None, 'data_version': 0}
            reflector_samples = []
        student_samples = load(c.state['data_path']) if c.state.get('data_path') else []
        self.validate_pool(student_samples, c.improve_rows)
        initial_student_ids = [s['sample_id'] for s in student_samples]
        initial_reflector_ids = [s['sample_id'] for s in reflector_samples]
        failures = []
        # D_M: independent Student samples. No teacher-generated gold targets.
        for row in rows:
            positives, negatives = [], []
            task_key = digest([row['domain'], row['task_id']])[:20]
            for attempt in range(self.k):
                episode = root / 'sampling' / task_key / str(attempt)
                outcome = services.rerest_execute(row, c.state, episode,
                    seed=c.seed + c.iteration * 10000 + attempt, temperature=self.temperature)
                meta['sampled_episodes'] += 1
                if outcome.get('error'):
                    raise RuntimeError('Unresolved infrastructure failure in Re-ReST sampling')
                if outcome['resolved']:
                    positives.append(episode)
                    student_samples.extend(self.samples(row, episode))
                else:
                    negatives.append(episode)
                    failures.append((row, episode))
            # D_M^R: cross-pair each observed failure with same-task successes.
            for bad in negatives:
                for good in positives:
                    reflector_samples.extend(self.samples(row, good, role='reflector', failed_episode=bad))
        # D_R^R: zero-shot (or independently continued) Reflector bootstrapping.
        # One correction per failed attempt, as in the paper's default setting.
        for index, (row, bad) in enumerate(failures):
            episode = root / 'reflector-bootstrap' / str(index)
            outcome = services.rerest_execute(row, reflector, episode, failed_episode=bad,
                seed=c.seed + c.iteration * 10000 + 1000 + index, temperature=self.temperature)
            meta['bootstrap_episodes'] += 1
            if outcome.get('error'):
                raise RuntimeError('Unresolved infrastructure failure in Reflector bootstrap')
            if outcome['resolved']:
                reflector_samples.extend(self.samples(row, episode, role='reflector', failed_episode=bad))

        def pool(role, records, initial_ids):
            seen, unique = set(), []
            for item in records:
                identity = digest([item['split_group'], item['messages'], item['target'], item.get('tools')])
                if identity not in seen:
                    unique.append(item)
                    seen.add(identity)
            directory = root / (role + '-data')
            path = directory / 'pool.jsonl'
            save(path, unique)
            write_json(directory / 'progress.json', {'initial_ids': initial_ids})
            cfg, _ = self.training_config(c, self.settings[role], role=role)
            contract = {'qualification': cfg['qualification'], 'data_training': cfg['data_training']}
            ready = readiness(unique, set(initial_ids), contract)
            write_json(directory / 'readiness.json', ready)
            meta[role + '_samples'] = len(unique)
            return path, ready

        def decline(reason):
            write_json(root / 'summary.json', {**meta, 'status': reason})
            return OperatorResult(metadata=meta, reason=reason)

        reflector_pool, ready = pool('reflector', reflector_samples, initial_reflector_ids)
        if not ready['ready']:
            meta['reflector_readiness'] = ready
            return decline('insufficient_reflector_supervision')
        # This is an actual independent SFT job, NOT a prompt-only reflector.
        from operators.model_rsi import EffectiveDataRejected
        from controller.assistance_protocol import TrainingHealthRejected
        try:
            reflector, reflector_info = services.rerest_train(reflector, reflector_pool,
                root / 'reflector-training', role='reflector', settings=self.settings['reflector'])
        except (EffectiveDataRejected, TrainingHealthRejected) as exc:
            meta['training_rejection'] = {'role': 'reflector', 'type': type(exc).__name__, 'reason': str(exc)}
            return decline('reflector_training_rejected')
        if not reflector.get('adapter_path') or reflector['model'] == c.state['model']:
            raise ValueError('Reflector training did not produce an independent checkpoint')
        reflector['data_path'] = str(reflector_pool)
        self._state['reflector'] = {'state': reflector, 'pool': str(reflector_pool),
            'pool_sha256': file_sha256(reflector_pool),
            'adapter_sha256': adapter_identity(reflector['adapter_path']), 'iteration': c.iteration}
        meta['reflector_training'] = reflector_info
        # D_R: only the TRAINED Reflector now supplies Student correction data.
        for index, (row, bad) in enumerate(failures):
            episode = root / 'trained-reflector' / str(index)
            outcome = services.rerest_execute(row, reflector, episode, failed_episode=bad,
                seed=c.seed + c.iteration * 10000 + 2000 + index, temperature=self.temperature)
            meta['trained_reflector_episodes'] += 1
            if outcome.get('error'):
                raise RuntimeError('Unresolved infrastructure failure in trained Reflector')
            if outcome['resolved']:
                meta['trained_reflector_successes'] += 1
                student_samples.extend(self.samples(row, episode))
        student_pool, ready = pool('student', student_samples, initial_student_ids)
        if not ready['ready']:
            meta['student_readiness'] = ready
            return decline('insufficient_student_supervision')
        self.validate_pool(load(student_pool), c.improve_rows)
        try:
            candidate, info = services.rerest_train(c.state, student_pool,
                root / 'student-training', role='student', settings=self.settings['student'])
        except (EffectiveDataRejected, TrainingHealthRejected) as exc:
            meta['training_rejection'] = {'role': 'student', 'type': type(exc).__name__, 'reason': str(exc)}
            return decline('student_training_rejected')
        if (not candidate.get('adapter_path') or candidate['model'] in (reflector['model'], c.state['model'])
                or Path(candidate['adapter_path']).resolve() == Path(reflector['adapter_path']).resolve()):
            raise ValueError('Student and Reflector must have distinct trained checkpoints')
        candidate.update(data_path=str(student_pool), data_version=c.state.get('data_version', 0) + 1)
        meta.update(student_training=info, derivation={'source': 'rerest_independent_sft'},
                    reflector_model=reflector['model'], student_model=candidate['model'],
                    new_student_samples=meta['student_samples'] - len(initial_student_ids))
        write_json(root / 'summary.json', {**meta, 'status': 'candidate_ready'})
        return OperatorResult(candidate, meta)
