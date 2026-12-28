"""ToolGrad Data-RSI: independent answer-first synthesis followed by fixed SFT."""
import math
import os
from pathlib import Path

from librsi.api import Availability, Operator, OperatorResult


class ToolGradData(Operator):
    kind = 'data'
    version = '1'

    @staticmethod
    def validate_pool(records, rows):
        from learning.trajectories import validate_pool
        return validate_pool(records, rows)

    @staticmethod
    def training_config(context, settings, records):
        from .toolgrad_services import training_config
        return training_config(context, settings, records)

    def generate(self, services, directory, **kwargs):
        if self.backend == 'bfcl_simulator':
            from .toolgrad_bfcl import generate
            return generate(services, directory, auxiliary=True, **kwargs)
        generate = services.toolgrad_bfcl_generate if self.backend == 'bfcl' else services.toolgrad_generate
        return generate(directory, **kwargs)

    @property
    def method_name(self):
        if self.backend == 'bfcl_simulator':
            return 'ToolGrad-Simulator'
        return 'ToolGrad-BFCL' if self.backend == 'bfcl' else 'ToolGrad'

    def __init__(self, catalog_path=None, catalog_sha256=None, workflows=500, steps=10,
                 batch_size=50, num_proposals=3, max_attempts=3, workers=3,
                 candidate_tools=10, negative_ratio=0.0, distractors='embedding',
                 embedding_model='sentence-transformers/all-MiniLM-L6-v2',
                 embedding_revision='c9745ed1d9f207416be6d2e6f8de32d1f16199bf',
                 endpoint='http://127.0.0.1:8080/rapidapi', timeout=30,
                 temperature=0.7, training=None, backend='toolbench'):
        super().__init__()
        if backend not in ('toolbench', 'bfcl', 'bfcl_simulator'):
            raise ValueError('Unknown ToolGrad execution backend')
        if backend in ('bfcl', 'bfcl_simulator') and negative_ratio != 0:
            raise ValueError('BFCL trajectory profile requires negative_ratio=0')
        self.backend = backend
        for name, value in locals().copy().items():
            if name in ('workflows', 'steps', 'batch_size', 'num_proposals', 'max_attempts', 'workers', 'candidate_tools'):
                if type(value) is not int or value < 1:
                    raise ValueError(name + ' must be a positive integer')
        if workers > num_proposals or num_proposals > batch_size:
            raise ValueError('Require workers <= num_proposals <= batch_size')
        if distractors not in ('embedding', 'random'):
            raise ValueError('Unknown ToolGrad distractor mode')
        for name, value, low, high in [('temperature', temperature, 0, 2),
                                      ('negative_ratio', negative_ratio, 0, 1), ('timeout', timeout, 1, 600)]:
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError('Invalid ' + name)
        defaults = {'epochs': 3, 'learning_rate': 0.00001, 'effective_batch_size': 2,
                    'min_samples': 8, 'min_tasks': 2}
        if training is not None and (not isinstance(training, dict) or set(training) - set(defaults)):
            raise ValueError('Unknown ToolGrad SFT settings')
        self.training = {**defaults, **(training or {})}
        for key, val in self.training.items():
            if key == 'learning_rate':
                if type(val) not in (int, float) or not math.isfinite(val) or not 0 < val <= .01:
                    raise ValueError('Invalid learning rate')
            elif type(val) is not int or val < 1:
                raise ValueError('Training counts must be positive integers')
        self.catalog_path, self.catalog_sha256 = catalog_path, catalog_sha256
        self.settings = dict(workflows=workflows, steps=steps, batch_size=batch_size,
            num_proposals=num_proposals, max_attempts=max_attempts, workers=workers,
            candidate_tools=candidate_tools, negative_ratio=negative_ratio, distractors=distractors,
            embedding_model=embedding_model, embedding_revision=embedding_revision,
            endpoint=endpoint, timeout=timeout, temperature=temperature)

    def available(self, c):
        if self.backend == 'bfcl_simulator':
            from .toolgrad_simulator_catalog import environments
            return Availability(bool(environments()), 'auxiliary_bfcl_simulators',
                {'teacher_required': getattr(c, 'config', {}).get('inference_mode') != 'student_only', 'toolbench_key_required': False,
                 'data_source': 'frozen_auxiliary_simulator_catalog'})
        if self.backend == 'bfcl':
            from .toolgrad_bfcl import scenarios
            present = bool(scenarios(c.improve_rows))
            return Availability(present, 'bfcl_simulator_scenarios' if present else
                'bfcl_simulator_requires_multiturn_improve_scenarios',
                {'teacher_required': True, 'toolbench_key_required': False})
        if not self.catalog_path or not self.catalog_sha256:
            return Availability(False, 'toolgrad_requires_catalog_and_sha256')
        if not Path(self.catalog_path).is_file():
            return Availability(False, 'toolgrad_catalog_missing')
        if not os.environ.get('TOOLBENCH_KEY'):
            return Availability(False, 'toolgrad_requires_toolbench_key')
        return Availability(True, metadata={'teacher_required': True,
            'data_source': 'independent_toolbench'})

    def improve(self, c, services):
        from librsi.operator_v1.protocol import enabled as operator_v1_enabled
        if operator_v1_enabled(c.config):
            from librsi.operator_v1.data_driver import bind, run
            bind(self,c,services)
            return run(self,c,services)
        from common import write_json
        from learning.ordered_pool import load, save
        from .toolgrad_samples import readiness
        available = self.available(c)
        if not available.available:
            return OperatorResult(reason=available.reason)
        root = c.workdir / 'toolgrad'
        old = load(c.state['data_path']) if c.state.get('data_path') else []
        self.validate_pool(old, c.improve_rows)
        settings = dict(self.settings)
        # An explicit execution cap permits shorter resumed campaigns while
        # keeping the original per-iteration seed stride and evaluation caches.
        limit = os.environ.get('LIBRSI_TOOLGRAD_WORKFLOW_LIMIT')
        if limit is not None:
            if not limit.isdecimal() or int(limit) < 1:
                raise ValueError('LIBRSI_TOOLGRAD_WORKFLOW_LIMIT must be a positive integer')
            settings['workflows'] = min(settings['workflows'], int(limit))
        generated, metrics = self.generate(services, root / 'generation',
            catalog_path=self.catalog_path, catalog_sha256=self.catalog_sha256,
            settings=settings, seed=c.seed + c.iteration * self.settings['workflows'])
        seen, pool = set(), []
        for item in old + generated:
            if item['sample_id'] not in seen:
                pool.append(item)
                seen.add(item['sample_id'])
        self.validate_pool(pool, c.improve_rows)
        data = root / 'data' / 'pool.jsonl'
        save(data, pool)
        initial_ids = {s['sample_id'] for s in old}
        write_json(data.parent / 'progress.json', {'initial_ids': sorted(initial_ids)})
        cfg, _ = self.training_config(c, self.training, pool)
        ready = readiness(pool, initial_ids, cfg)
        meta = {**metrics, 'method': self.method_name,
                'pool_size': len(pool), 'new_samples': len(pool) - len(old), 'readiness': ready}
        write_json(data.parent / 'readiness.json', ready)
        if not ready['ready']:
            write_json(root / 'summary.json', {**meta, 'status': 'insufficient_supervision'})
            return OperatorResult(metadata=meta, reason='insufficient_toolgrad_supervision')
        from operators.model_rsi import EffectiveDataRejected
        from controller.assistance_protocol import TrainingHealthRejected
        try:
            candidate, info = services.toolgrad_train(c.state, data, root / 'training', settings=self.training)
        except (EffectiveDataRejected, TrainingHealthRejected) as exc:
            meta['training_rejection'] = str(exc)
            write_json(root / 'summary.json', {**meta, 'status': 'training_rejected'})
            return OperatorResult(metadata=meta, reason='toolgrad_training_rejected')
        if not candidate.get('adapter_path') or candidate['model'] == c.state['model']:
            raise ValueError('ToolGrad requires an actually trained Student checkpoint')
        candidate.update(data_path=str(data), data_version=c.state.get('data_version', 0) + 1)
        meta['training'] = info
        write_json(root / 'summary.json', {**meta, 'status': 'candidate_ready'})
        return OperatorResult(candidate, meta)
