"""ALFWorld learning campaigns with verified supervision and LoRA training."""
import copy
import json
import math
from pathlib import Path

from librsi.api import Context
from .campaign import bootstrap, Services as HarnessServices, paired_gate, ROOT
from .evaluation import run_episode, replay
from .harness import initial, save
from .io import digest, read, sha256, write
from .learning_samples import samples, validate_pool, failure_context, assisted_messages
from .tasks import load, subset, verify_game
from .task_protocol import binding as protocol_binding

bootstrap()
from librsi.operators.rerest import ReReSTData
from librsi.operators.llambo import LLAMBOModel
from librsi.operators.rerest_samples import readiness


class ALFWorldReReST(ReReSTData):
    domain = 'alfworld'
    samples = staticmethod(samples)
    validate_pool = staticmethod(validate_pool)

    def _rows(self, context):
        from common import is_validation_group
        rows = super()._rows(context)
        present = {is_validation_group(r['split_group']) for r in rows}
        if len(present) == 1:
            missing = not next(iter(present))
            candidates = [r for r in context.improve_rows if is_validation_group(r['split_group']) == missing]
            if candidates:
                rows[-1] = min(candidates, key=lambda r: digest([context.seed, context.iteration, r['task_id']]))
        return rows

    @staticmethod
    def reflector_base_model(context):
        return context.config['student']['name']

    @staticmethod
    def training_config(context, settings, *, role):
        cfg = copy.deepcopy(context.config)
        cfg['qualification'] = {'min_samples': settings['min_samples'], 'min_tasks': settings['min_tasks'],
                                'min_domains': 1, 'min_failure_types': 0}
        cfg['data_training'] = {'min_new_verified_train_samples': 1}
        recipe = {k: settings.get(k, context.config['training'][k])
                  for k in ('learning_rate', 'effective_batch_size', 'epochs')}
        return cfg, {**recipe, 'failure_weight': 1.0}


class ALFWorldLLAMBO(LLAMBOModel):
    domain = 'alfworld'

    def evaluation_rows(self, context):
        from common import is_validation_group
        groups = context.config.get('fixed_improve', {}).get('validation')
        return [r for r in sorted(context.improve_rows, key=lambda r: digest([context.seed, r]))
                if is_validation_group(r['split_group'], groups)][:self.params['eval_size']]


class Services(HarnessServices):
    domain_label = 'ALFWorld'
    sample_builder = staticmethod(lambda *a, **k: samples(*a, **k))
    pool_validator = staticmethod(lambda *a, **k: validate_pool(*a, **k))
    failure_builder = staticmethod(lambda *a, **k: failure_context(*a, **k))
    message_assister = staticmethod(lambda *a, **k: assisted_messages(*a, **k))
    replay_runner = staticmethod(lambda *a, **k: replay(*a, **k))
    training_configuration = staticmethod(lambda *a, **k: ALFWorldReReST.training_config(*a, **k))

    @staticmethod
    def teacher_backend(**kwargs):
        from .learning_backend import Backend
        return Backend(**kwargs)

    def __init__(self, *, backend, **kwargs):
        super().__init__(client=None, **kwargs)
        self.backend = backend
        self.rows = kwargs['rows']
        self.context = None
        self.baseline_reuse = None
        self.bootstrap_directory = None
        self.costs.update(training_runs=0, training_seconds=0, sampled_episodes=0)

    def evaluate(self, state, directory, rows, *, resume=None):
        if self.baseline_reuse is not None:
            cached = self.baseline_reuse.evaluate(state, directory, rows)
            if cached is not None:
                return cached
        previous = self.model
        self.model = state['model']
        resume = getattr(self, 'resume_evaluations', False) if resume is None else resume
        try:
            if resume:
                return super().evaluate(state, directory, rows, resume=True,
                                        client_factory=lambda: self.backend.client(state))
            self.client = self.backend.client(state)
            return super().evaluate(state, directory, rows)
        finally:
            self.model = previous

    def rerest_execute(self, row, state, directory, *, seed, temperature, failed_episode=None,
                       assistance=None, backend=None):
        if row.get('split_role') != 'improve' or self.allowed.get(row['task_id']) != digest(row):
            raise ValueError('Re-ReST sampling requires unchanged Improve tasks')
        artifact = self.read_harness({**state, 'model': self.model})
        failure = self.failure_builder(row, failed_episode) if failed_episode else None
        client = (backend or self.backend).client(state)
        calls = []
        def complete(messages, **kwargs):
            actual = self.message_assister(messages, failure, assistance) if failure else messages
            response, usage, request_hash = client(actual, **kwargs)
            calls.append({'clean_messages': copy.deepcopy(messages), 'messages': copy.deepcopy(actual),
                          'response': response, 'usage': usage, 'model': state['model'],
                          'request_sha256': request_hash})
            write(Path(directory) / 'rerest-calls.json', calls)
            return response, usage, request_hash
        execution = {**self.config['execution'], 'temperature': temperature}
        result = self.episode_runner(row, data_root=self.data_root, output=directory, completion=complete,
            model=state['model'], model_seed=seed, env_seed=self.env_seed, env_python=self.env_python,
            harness=artifact, **execution)
        write(Path(directory) / 'rerest-calls.json', calls)
        binding = {'row_sha256': digest(row), 'model': state['model'],
              'data_root': str(Path(self.data_root).resolve()), 'seed': seed, 'temperature': temperature,
              'failed_episode': str(Path(failed_episode).resolve()) if failed_episode else None}
        if assistance:
            binding['assistance'] = assistance
        write(Path(directory) / 'rerest-binding.json', binding)
        for key in ('model_calls', 'input_tokens', 'output_tokens', 'environment_steps'):
            self.costs[key] += result[key]
        self.costs['sampled_episodes'] += 1
        self.costs['usage_complete'] &= result['usage_complete']
        self.flush()
        if not result['complete']:
            raise RuntimeError('Re-ReST sampling infrastructure error: ' + str(result.get('error')))
        self.replay_runner(directory, self.data_root, env_python=self.env_python)
        return result

    def decico_retry(self, row, state, directory, *, action, failed_episode, seed):
        if action == 'student_retry':
            return self.rerest_execute(row, state, directory, seed=seed, temperature=0.7)
        if action == 'temporary_harness':
            return self.rerest_execute(row, state, directory, seed=seed, temperature=0.7,
                failed_episode=failed_episode, assistance='decico_temporary_harness')
        if action != 'teacher':
            raise ValueError('Unknown DeciCo assistance route')
        teacher = self.config['teacher']
        self.backend.close()
        backend = self.teacher_backend(base=teacher['path'], model=teacher['name'], gpu=self.backend.gpu,
                          python=self.backend.python, settings=self.config['backend'],
                          output=Path(directory).parent / 'teacher')
        try:
            solver = {**state, 'model': teacher['name'], 'adapter_path': None}
            return self.rerest_execute(row, solver, directory, seed=seed, temperature=0.7,
                failed_episode=failed_episode, assistance='decico_temporary_harness', backend=backend)
        finally:
            backend.close()

    def train(self, state, pool, directory, *, role, recipe, settings):
        from learning.ordered_pool import load as load_pool
        records = load_pool(pool)
        self.pool_validator(records, self.rows, role=role)
        cfg, _ = self.training_configuration(self.context, settings, role=role)
        contract = {'qualification': cfg['qualification'], 'data_training': cfg['data_training'],
                    'initial_ids': [], 'supervision_role': self.domain + '_' + role,
                    'failure_priorities': sorted({f for s in records for f in s.get('failure_labels', [])})}
        if 'fixed_improve' in cfg:
            contract['validation_groups'] = cfg['fixed_improve']['validation']
        ready = readiness(records, set(), contract)
        if not ready['ready']:
            raise ValueError('Training supervision is unqualified: ' + str(ready))
        recovery = getattr(self, 'data_recovery', None)
        if recovery and recovery.training_pending and Path(directory) == self.output / 'round-000/decico/training':
            recovery.training_pending = False
        else:
            self.costs['training_runs'] += 1
        self.flush()
        candidate, info = self.backend.train(state, pool, directory, role=role, recipe=recipe,
            contract=contract, seed=self.config['seed'])
        self.costs['training_seconds'] += info.get('seconds', 0)
        self.flush()
        return candidate, info

    def rerest_train(self, state, pool, directory, *, role, settings):
        _, recipe = self.training_configuration(self.context, settings, role=role)
        return self.train(state, pool, directory, role=role, recipe=recipe, settings=settings)

    def train_recipe(self, recipe, directory, *, history, context_identity):
        from librsi.operator_v1.runtime import invoke_training
        return invoke_training(self.context,recipe,directory,lambda:self._train_recipe_unmetered(recipe,directory,history=history,context_identity=context_identity))

    def _train_recipe_unmetered(self, recipe, directory, *, history, context_identity):
        return self.train(self.context.state, self.context.state['data_path'], directory,
                          role='student', recipe=recipe, settings=self.config['qualification_settings'])

    def toolgrad_train(self, state, pool, directory, *, settings):
        _, recipe = self.training_configuration(self.context, settings, role='student')
        return self.train(state, pool, directory, role='student', recipe=recipe, settings=settings)

    def llambo_complete(self, payload, directory, *, seed):
        self.client = self.backend.client(self.context.state)
        return self.reflect('Optimize an ' + self.domain_label + ' LoRA SFT recipe. Predictions are estimates, not measurements. '
                            'Return only the requested JSON.\n' + json.dumps(payload, ensure_ascii=False),
                            directory, temperature=0.7, seed=seed)


def operator_types():
    from .decico import ALFWorldDeciCo
    from .toolgrad import ALFWorldToolGrad
    return {'rerest': ALFWorldReReST, 'llambo': ALFWorldLLAMBO, 'toolgrad': ALFWorldToolGrad,
            'decico_llambo': ALFWorldLLAMBO, 'decico': ALFWorldDeciCo}


rerest_class = ALFWorldReReST


def prepare(config, partition, data_root, *, runtime=None):
    import sys
    runtime = runtime or sys.modules[__name__]
    load, subset, verify_game = runtime.load, runtime.subset, runtime.verify_game
    methods = runtime.operator_types()
    from common import is_validation_group
    from modeling.recipe_space import normalize
    cfg = read(config)
    required = {'method', 'rounds', 'seed', 'max_proposal_calls', 'operator', 'execution', 'subsets',
                'backend', 'qualification_settings', 'training', 'recipe_space', 'bootstrap_samples_per_task'}
    if not isinstance(cfg, dict) or cfg.get('method') not in ('rerest', 'llambo', 'toolgrad', 'decico_llambo'):
        raise ValueError('Invalid ALFWorld learning configuration')
    from librsi.operator_v1.readiness import require_live_readiness
    if not check:require_live_readiness(cfg)
    alternating = cfg['method'] == 'decico_llambo'
    optional = {'task_protocol'} | ({'parallel_evaluation'} if hasattr(runtime, 'validate_parallel') else set()) | ({'fixed_improve'} if alternating else set())
    if set(cfg) - optional != required | ({'decico', 'teacher'} if alternating else set()):
        raise ValueError('Invalid ALFWorld learning configuration fields')
    if hasattr(runtime, 'validate_parallel'):
        runtime.validate_parallel(cfg)
    if alternating:
        methods['decico'](**cfg['decico'])
        from modeling.teacher import DEFAULT
        teacher = cfg['teacher']
        if set(teacher) != {'name', 'path'} or teacher['name'] != DEFAULT or not Path(teacher['path']).is_absolute():
            raise ValueError('Alternating ALFWorld requires the fixed local Teacher')
    for key in ('rounds', 'max_proposal_calls', 'bootstrap_samples_per_task'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(key + ' must be positive')
    if type(cfg['seed']) is not int or cfg['seed'] < 0:
        raise ValueError('seed must be nonnegative')
    execution = cfg['execution']
    if (set(execution) != {'max_steps', 'seconds', 'request_timeout', 'temperature', 'available_actions'} or
            type(execution['max_steps']) is not int or execution['max_steps'] < 1 or
            any(type(execution[k]) not in (int, float) or not math.isfinite(execution[k]) or execution[k] <= 0
                for k in ('seconds', 'request_timeout')) or
            type(execution['temperature']) not in (int, float) or not 0 <= execution['temperature'] <= 2 or
            type(execution['available_actions']) is not bool):
        raise ValueError('Invalid fixed episode budgets')
    settings = cfg['backend']
    if (set(settings) - {'checkpoint_keep'} != {'max_length', 'max_new_tokens', 'load_timeout', 'training_timeout',
                         'gpu_min_free_mb', 'gpu_reserve_mb'} or
            any(type(v) is not int or v < 1 for v in settings.values()) or
            settings.get('checkpoint_keep', 2) < 2 or
            settings['max_new_tokens'] >= settings['max_length']):
        raise ValueError('Invalid backend budgets')
    normalize(cfg['training'], cfg['recipe_space'])
    # Reuse the fixed-SFT setting validator, including qualification floors.
    ReReSTData(reflector_training=cfg['qualification_settings'], student_training=cfg['qualification_settings'])
    if set(cfg['subsets']) != {'improve', 'selection', 'audit'}:
        raise ValueError('Invalid roles; sealed_test is not available to optimization')
    from .task_protocol import selector
    subset = selector(cfg, subset, domain=getattr(runtime, '__package__', 'librsi.alfworld').rsplit('.', 1)[-1])
    rows = {}
    fixed = cfg.get('fixed_improve')
    if fixed is not None:
        if (not isinstance(fixed, dict) or set(fixed) != {'train', 'validation', 'reserve'}
                or any(not isinstance(groups, list) or not groups for groups in fixed.values())
                or cfg['subsets']['improve'] is not None):
            raise ValueError('Fixed Improve needs separate train, validation and reserve groups')
        members = [g for groups in fixed.values() for g in groups]
        if any(not isinstance(g, str) for g in members) or len(set(members)) != len(members):
            raise ValueError('Fixed Improve groups overlap or are invalid')
    for role, size in cfg['subsets'].items():
        source, manifest = load(partition, role)
        rows[role] = subset(source, size)
        if role == 'improve' and fixed is not None:
            if not set(members) <= {r['split_group'] for r in source}:
                raise ValueError('Fixed Improve group absent from source partition')
            active = set(fixed['train'] + fixed['validation'])
            rows[role] = [r for r in source if r['split_group'] in active]
        if not rows[role]:
            raise ValueError('Empty role: ' + role)
        for row in rows[role]:
            verify_game(row, data_root)
    groups = fixed['validation'] if fixed is not None else None
    if {is_validation_group(r['split_group'], groups) for r in rows['improve']} != {False, True}:
        raise ValueError('Improve subset needs both training and internal validation groups; increase its size')
    operator = methods[cfg['method']](**cfg['operator'])
    if cfg['method'] == 'toolgrad' and operator.settings['steps'] > cfg['execution']['max_steps']:
        raise ValueError('ToolGrad workflow length cannot exceed the fixed episode action budget')
    return cfg, rows, manifest, operator


def collect(services, state, directory):
    from learning.ordered_pool import save as save_pool
    records = []
    for row in services.rows:
        for attempt in range(services.config['bootstrap_samples_per_task']):
            episode_dir = Path(directory) / row['task_id'] / str(attempt)
            outcome = services.rerest_execute(row, state, episode_dir,
                seed=services.config['seed'] + attempt, temperature=0.7)
            if outcome['resolved']:
                records.extend(services.sample_builder(row, episode_dir))
    unique = {}
    for s in records:
        unique.setdefault(digest([s['split_group'], s['messages'], s['target']]), s)
    pool = Path(directory) / 'pool.jsonl'
    save_pool(pool, list(unique.values()))
    return str(pool.resolve())


from librsi.experiment_timing import timed_experiment


@timed_experiment
def learn(config, partition, data_root, output, *, model=None, base_model=None, gpu=None,
          python=None, env_python=None, pool=None, reuse_baseline=None, reuse_audit=None, resume_data=False,
          resume_round_audits=False, check=False, runtime=None):
    import sys
    import importlib
    from learning.ordered_pool import load as load_pool
    runtime = runtime or sys.modules[__name__]
    backend_module = importlib.import_module(runtime.__package__ + '.learning_backend')
    Backend, claim_gpu = backend_module.Backend, backend_module.claim_gpu
    Services = runtime.Services
    save, initial, validate_pool = runtime.save, runtime.initial, runtime.validate_pool
    cfg, rows, manifest, model_operator = prepare(config, partition, data_root, runtime=runtime)
    from librsi.operator_v1.readiness import require_live_readiness
    if not check:require_live_readiness(cfg)
    alternating = cfg['method'] == 'decico_llambo'
    if resume_round_audits and (not alternating or not reuse_audit or resume_data or pool):
        raise ValueError('Round Audit recovery needs the original alternating run and reused Audit')
    if resume_data and (not alternating or not reuse_baseline or check):
        raise ValueError('Data resume requires the original alternating baseline and actual execution')
    if alternating:
        data_operator = runtime.operator_types()['decico'](**cfg['decico'])
    if reuse_baseline and (not alternating or not model or not base_model or pool):
        raise ValueError('Baseline reuse requires an alternating run, its base model and no separate pool')
    reuse = None
    if reuse_baseline:
        from .baseline_reuse import BaselineReuse
        reuse = BaselineReuse(reuse_baseline, cfg, rows, manifest, partition, model, base_model)
        pool = reuse.pool
    if reuse_audit:
        if reuse_baseline or not model or not base_model:
            raise ValueError('Audit reuse needs its original base model and a single reuse source')
        from .baseline_reuse import BaselineReuse
        reuse = BaselineReuse(reuse_audit, cfg, rows, manifest, partition, model, base_model, audit_only=True)
    report = {'task_protocol': protocol_binding(cfg), 'complete': True, 'method': cfg['method'], 'status': 'validated_without_model_or_GPU_calls',
              'role_counts': {k: len(v) for k, v in rows.items()}, 'model_calls': 0, 'training_runs': 0}
    if pool:
        validate_pool(load_pool(pool), rows['improve'])
    if check and not resume_round_audits:
        return report
    if not model or not base_model or gpu is None:
        raise ValueError('Learning requires --model, --base-model, and an explicit free --gpu')
    if sys.platform == 'win32':
        raise ValueError('Actual GPU learning runs on the Linux server')
    from modeling.architecture import validate_weights
    validate_weights(base_model, model)
    if alternating:
        validate_weights(cfg['teacher']['path'], cfg['teacher']['name'])
    output = Path(output).resolve()
    if not resume_round_audits:
        output.mkdir(parents=True, exist_ok=resume_data)
    cfg['student'] = {'name': model, 'path': str(Path(base_model).resolve())}
    state = {'model': model, 'harness': save(initial(), output / 'harnesses'), 'adapter_path': None,
             'data_path': str(Path(pool).resolve()) if pool else None, 'data_version': 0, 'recipe': cfg['training']}
    sources = [p for package in getattr(runtime, 'source_packages', ('librsi/alfworld',))
               for p in (ROOT / package).glob('*.py')] + [ROOT / p for p in
        ('librsi/operators/rerest.py', 'librsi/operators/llambo.py', 'decico_rsi/modeling/train.py',
         'librsi/operators/toolgrad.py', 'librsi/operators/toolgrad_core.py', 'librsi/operators/toolgrad_backend.py')]
    run_binding = {'task_protocol': protocol_binding(cfg), 'config': cfg, 'partition_sha256': sha256(Path(partition) / 'manifest.json'),
        'rows_sha256': {k: digest(v) for k, v in rows.items()}, 'base': cfg['student'], 'gpu': gpu,
        'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
        'backend': 'dedicated_local_transformers_not_shared_vllm', 'input_pool_sha256': sha256(pool) if pool else None,
        **({'audit_source' if reuse_audit else 'baseline_source': str(reuse.directory)} if reuse else {})}
    recovery = None
    round_recovery = None
    if resume_round_audits:
        from .round_audit_resume import RoundAuditResume
        round_recovery = RoundAuditResume(output, run_binding, state, rows, reuse)
        if check:
            return {**report, 'committed_rounds': len(round_recovery.events)}
    elif resume_data:
        from .data_recovery import DataRecovery
        recovery = DataRecovery(output, run_binding, state, reuse, rows['improve'])
    else:
        write(output / 'run.json', run_binding)
    if alternating and not round_recovery:
        write(output / 'schedule.json', ['decico' if i % 2 == 0 else 'llambo' for i in range(cfg['rounds'])])
    if not round_recovery:
        write(output / 'state.json', state)
    backend = None
    services = None
    report.update(complete=False, status='running')
    try:
        with claim_gpu(str(gpu), output) as uuid:
            backend = Backend(base=base_model, model=model, gpu=uuid, python=python or sys.executable,
                              settings=cfg['backend'], output=output)
            services = Services(backend=backend, rows=rows['improve'], model=model, data_root=data_root,
                output=output, env_python=env_python, config=cfg, env_seed=manifest['seed'])
            services.baseline_reuse = reuse if reuse_baseline else None
            services.data_recovery = recovery
            if round_recovery:
                round_recovery.admit()
                services.resume_evaluations = True
                services.costs = round_recovery.costs
                state = round_recovery.state
                baseline = read(output / 'audit-initial/summary.json')
            elif recovery:
                recovery.archive()
                services.costs = copy.deepcopy(recovery.costs)
                baseline = read(output / 'audit-initial/summary.json')
            elif reuse_audit:
                baseline = reuse.evaluate(state, output / 'audit-initial', rows['audit'])
            else:
                baseline = services.evaluate(state, output / 'audit-initial', rows['audit'])
            report['audit_initial_success_rate'] = baseline['task_success_rate']
            if (cfg['method'] == 'llambo' or alternating) and not state['data_path']:
                services.bootstrap_directory = output / 'bootstrap-pool'
                state['data_path'] = collect(services, state, services.bootstrap_directory)
                write(output / 'state.json', state)
            events = round_recovery.events if round_recovery else []
            audit_curve = []

            def audit_round(iteration, retained):
                audit = services.evaluate(retained, output / f'round-{iteration:03d}' / 'audit', rows['audit'])
                audit_curve.append({'iteration': iteration, 'model': retained['model'],
                                    'scored_episodes': audit['scored_episodes'],
                                    'task_success_rate': audit['task_success_rate']})
                write(output / 'audit-curve.json', audit_curve)

            if round_recovery:
                for e in events:
                    i = e['iteration']
                    op = data_operator if e['operator'] == 'decico' else model_operator
                    op.load_state_dict(read(output / f'round-{i:03d}' / 'operator-state.json'))
                    audit_round(i, e['candidate'] if e['accepted'] else e['parent'])
            for iteration in range(len(events), cfg['rounds']):
                directory = output / f'round-{iteration:03d}'
                method = ('decico' if iteration % 2 == 0 else 'llambo') if alternating else cfg['method']
                operator = data_operator if method == 'decico' else model_operator
                if alternating:
                    write(directory / 'operator.json', {'iteration': iteration, 'method': method, 'kind': operator.kind})
                context = Context(copy.deepcopy(state), {}, copy.deepcopy(rows['improve']), cfg,
                                  iteration, cfg['seed'], directory, history=events)
                context.benchmark_services = services
                setattr(context, services.domain + '_services', services)
                services.context = context
                services.round_proposals = 0
                if method == 'llambo' and state.get('data_path'):
                    records = load_pool(state['data_path'])
                    validate_pool(records, rows['improve'])
                    q, _ = runtime.rerest_class.training_config(context, cfg['qualification_settings'], role='student')
                    ready = readiness(records, set(), {'qualification': q['qualification'], 'data_training': q['data_training'],
                                      'validation_groups': cfg.get('fixed_improve', {}).get('validation')})
                    context.model_qualification = {**ready, 'qualified': ready['ready']}
                    write(directory / 'pool-readiness.json', ready)
                outcome = operator.improve(context, services)
                event = {'iteration': iteration, 'parent': copy.deepcopy(state), 'accepted': False,
                         'reason': outcome.reason, 'search': outcome.metadata}
                if alternating:
                    event['operator'] = method
                if outcome.candidate is not None:
                    from librsi.runtime import validate_candidate
                    candidate = outcome.candidate
                    validate_candidate(operator.kind, state, candidate)
                    event['candidate'] = candidate
                    for role in ('selection',):
                        p = services.evaluate(state, directory / (role + '-parent'), rows[role])
                        c = services.evaluate(candidate, directory / (role + '-candidate'), rows[role])
                        event[role] = paired_gate(p, c, rows[role])
                        if not event[role]['pass']:
                            event['reason'] = role + '_not_improved'
                            break
                    else:
                        event.update(accepted=True, reason='selection_improved')
                write(directory / 'decision.json', event)
                if event['accepted']:
                    state = copy.deepcopy(event['candidate'])
                    write(output / 'state.json', state)
                events.append(event)
                write(output / 'events.json', events)
                write(directory / 'operator-state.json', operator.state_dict())
                if alternating:
                    audit_round(iteration, state)
            final = services.evaluate(state, output / 'audit-final', rows['audit'])
            report.update(complete=True, status='completed', accepted_rounds=sum(e['accepted'] for e in events),
                          final_state=state, audit_success_rate=final['task_success_rate'])
    except Exception as exc:
        report.update(status='aborted', error={'type': type(exc).__name__, 'message': str(exc)}, last_committed_state=state)
        raise
    finally:
        if backend:
            backend.close()
        if services:
            if hasattr(services, 'close_environments'):
                services.close_environments()
            report.update(costs=services.costs, model_calls=services.costs['model_calls'], training_runs=services.costs['training_runs'])
        write(output / 'summary.json', report)
    return report
