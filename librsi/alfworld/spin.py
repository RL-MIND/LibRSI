"""Native SPIN with fixed Improve positives and the shared single-Selection gate."""
import copy
import math
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

from .campaign import bootstrap, paired_gate, ROOT
bootstrap()
from librsi.api import Context
from librsi.operators.spin import SPINModel
from .harness import initial, save
from .io import digest, read, sha256, write
from .tasks import load, subset, verify_game
from .task_protocol import binding as protocol_binding
from .spin_backend import Backend, Services
from . import spin_samples


class ALFWorldSPIN(SPINModel):
    domain = 'alfworld'

    def demonstrations(self, rows, context, services):
        return spin_samples.for_rows(services.demonstrations(), rows)

    def demonstration_binding(self, context, services):
        return {'demonstration_pool_sha256': services.pool_sha256}


def prepare(config, partition, data_root, pool, *, runtime=None):
    task_load, task_subset, task_verify = (runtime.load, runtime.subset, runtime.verify_game) if runtime else (load, subset, verify_game)
    sample_api = runtime.spin_samples if runtime else spin_samples
    operator_type = runtime.Operator if runtime else ALFWorldSPIN
    cfg = read(config)
    if cfg.get('method') != 'spin' or cfg.get('inference_mode') != 'student_only':
        raise ValueError('Native SPIN requires method=spin and inference_mode=student_only')
    if any(cfg.get(k) is not None for k in ('teacher', 'data_service', 'user_simulator')):
        raise ValueError('SPIN does not use an auxiliary generation model')
    if type(cfg['rounds']) is not int or cfg['rounds'] < 1 or type(cfg['seed']) is not int or cfg['seed'] < 0:
        raise ValueError('Invalid SPIN rounds/seed')
    if set(cfg['subsets']) != {'improve', 'selection', 'audit'}:
        raise ValueError('SPIN uses Improve, merged Selection and Audit; sealed-test is unavailable to search')
    execution = cfg['execution']
    if (set(execution) != {'max_steps', 'seconds', 'request_timeout', 'temperature', 'available_actions'}
            or type(execution['max_steps']) is not int or execution['max_steps'] < 1
            or any(type(execution[k]) not in (int, float) or not math.isfinite(execution[k]) or execution[k] <= 0
                   for k in ('seconds', 'request_timeout'))
            or type(execution['temperature']) not in (int, float) or not math.isfinite(execution['temperature'])
            or not 0 <= execution['temperature'] <= 2 or type(execution['available_actions']) is not bool):
        raise ValueError('Invalid fixed SPIN execution budgets')
    if execution['available_actions']:
        raise ValueError('SPIN fixed native demonstrations use the unaided action protocol')
    settings = cfg['backend']
    if (set(settings) != {'max_length', 'max_new_tokens', 'load_timeout', 'training_timeout', 'gpu_min_free_mb', 'gpu_reserve_mb'}
            or any(type(v) is not int or v < 1 for v in settings.values())
            or settings['max_new_tokens'] >= settings['max_length']):
        raise ValueError('Invalid SPIN backend budgets')
    if (set(cfg['training']) != {'gpu'} or type(cfg['training']['gpu']) not in (int, str)
            or not str(cfg['training']['gpu']).isdigit()):
        raise ValueError('SPIN requires one explicit nonnegative training GPU index')
    if (set(cfg['student']) != {'name', 'path'} or any(not isinstance(v, str) or not v for v in cfg['student'].values())
            or urlsplit(cfg['api_base']).scheme not in ('http', 'https') or not urlsplit(cfg['api_base']).netloc):
        raise ValueError('Explicit Student weights and inference endpoint required')
    parallel = cfg.get('parallel_evaluation')
    if parallel is not None and (not isinstance(parallel, dict) or set(parallel) != {'workers'}
            or type(parallel['workers']) is not int or not 1 <= parallel['workers'] <= 12):
        raise ValueError('SPIN parallel evaluation requires 1 to 12 workers')
    from .task_protocol import selector
    task_subset = selector(cfg, task_subset, domain=getattr(runtime, '__package__', 'librsi.alfworld').rsplit('.', 1)[-1])
    rows = {}
    for role, size in cfg['subsets'].items():
        source, manifest = task_load(partition, role)
        rows[role] = task_subset(source, size)
        if not rows[role]:
            raise ValueError('Empty SPIN role: ' + role)
        for row in rows[role]:
            task_verify(row, data_root)
    operator = operator_type(**cfg['operator'])
    examples = sample_api.demonstrations(pool, rows['improve'])
    train, val = sample_api.split_examples(examples, rows['improve'], operator.params, cfg['seed'])
    contract = {'pool': str(Path(pool).resolve()), 'pool_sha256': sha256(pool), 'rows': copy.deepcopy(rows['improve']),
        'partition': str(Path(partition).resolve()), 'partition_sha256': sha256(Path(partition) / 'manifest.json'),
        'split_seed': cfg['seed']}
    return cfg, rows, manifest, operator, contract, {'train': len(train), 'validation': len(val)}


from librsi.experiment_timing import timed_experiment


@timed_experiment
def run(config, partition, data_root, output, *, pool, python=None, env_python=None, check=False, runtime=None):
    prepare_run = runtime.prepare if runtime else prepare
    make_initial, save_artifact = (runtime.initial, runtime.save) if runtime else (initial, save)
    service_type, backend_type = (runtime.Services, runtime.Backend) if runtime else (Services, Backend)
    cfg, rows, manifest, operator, contract, counts = prepare_run(config, partition, data_root, pool)
    report = {'task_protocol': protocol_binding(cfg), 'complete': True, 'method': 'SPIN-' + ('WebShop' if runtime else 'ALFWorld'), 'rounds': cfg['rounds'],
        'role_counts': {k: len(v) for k, v in rows.items()}, 'demonstration_counts': counts,
        'model_calls': 0, 'training_runs': 0, 'status': 'validated_without_model_or_GPU_calls',
        'demonstration_policy': 'fixed_replay_verified_Improve_pool_not_regenerated_per_round',
        'demonstration_pool_sha256': contract['pool_sha256'], 'pool_creation_cost_included': False}
    if check:
        return report
    if sys.platform == 'win32':
        raise ValueError('Actual SPIN GPU learning runs on Linux')
    from modeling.architecture import validate_weights
    from modeling.training_backend import bind
    from .learning_backend import claim_gpu
    from librsi.deployment import assert_execution_allowed, assert_gpu_allowed
    assert_execution_allowed()
    assert_gpu_allowed(int(cfg['training']['gpu']), 'training')
    validate_weights(cfg['student']['path'], cfg['student']['name'])
    bind(cfg)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    frozen_pool = output / 'demonstrations/pool.jsonl'
    frozen_pool.parent.mkdir()
    frozen_pool.write_bytes(Path(pool).read_bytes())
    if sha256(frozen_pool) != contract['pool_sha256']:
        raise ValueError('SPIN demonstration pool changed during preparation')
    contract['pool'] = str(frozen_pool)
    state = {'model': cfg['student']['name'], 'harness': save_artifact(make_initial(), output / 'harnesses'),
        'adapter_path': None, 'data_path': str(frozen_pool), 'data_version': 0, 'recipe': None}
    sources = list((ROOT / 'librsi/alfworld').glob('*.py')) + [ROOT / p for p in (
        'librsi/operators/spin.py', 'librsi/operators/spin_data.py', 'librsi/operators/spin_recovery.py',
        'decico_rsi/modeling/spin_train.py', 'decico_rsi/modeling/spin_objective.py')]
    if runtime is not None: sources += list(Path(runtime.__file__).parent.glob('*.py'))
    write(output / 'run.json', {'task_protocol': protocol_binding(cfg), 'config': cfg, 'partition_sha256': contract['partition_sha256'],
        'rows_sha256': {k: digest(v) for k, v in rows.items()}, 'demonstrations': contract,
        'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
        'gate': 'strict improvement on merged Selection; ties reject',
        'audit': 'observational only', 'sealed_test': 'never evaluated during optimization'})
    write(output / 'state.json', state)
    events, curve = [], []
    backend = services = None
    report.update(complete=False, status='running')
    try:
        with claim_gpu(str(cfg['training']['gpu']), output) as uuid:
            backend = backend_type(api_base=cfg['api_base'], ownership_receipts=cfg.get('student_service_ownership'),
                base=cfg['student']['path'], model=cfg['student']['name'], gpu=str(cfg['training']['gpu']),
                python=python or os.environ.get('DECICO_RSI_TRAIN_PY', sys.executable), settings=cfg['backend'], output=output)
            backend.training_uuid = uuid
            services = service_type(backend=backend, demonstration_contract=contract, rows=rows['improve'],
                model=state['model'], data_root=data_root, output=output, env_python=env_python,
                config=cfg, env_seed=manifest['seed'])
            baseline = services.evaluate(state, output / 'audit-initial', rows['audit'])
            report['audit_initial_success_rate'] = baseline['task_success_rate']
            for iteration in range(cfg['rounds']):
                directory = output / f'round-{iteration:03d}'
                context = Context(copy.deepcopy(state), {}, copy.deepcopy(rows['improve']), cfg,
                                  iteration, cfg['seed'], directory, history=events)
                services.context = context
                outcome = operator.improve(context, services)
                # Healthy private learning state survives even an interrupted outer evaluation.
                write(directory / 'operator-state.json', operator.state_dict())
                event = {'iteration': iteration, 'operator': 'spin', 'parent': copy.deepcopy(state),
                         'accepted': False, 'reason': outcome.reason, 'search': outcome.metadata}
                if outcome.candidate is not None:
                    from librsi.runtime import validate_candidate
                    candidate = outcome.candidate
                    validate_candidate('model', state, candidate)
                    event['candidate'] = candidate
                    parent = services.evaluate(state, directory / 'selection-parent', rows['selection'])
                    child = services.evaluate(candidate, directory / 'selection-candidate', rows['selection'])
                    event['selection'] = paired_gate(parent, child, rows['selection'])
                    event.update(accepted=event['selection']['pass'],
                        reason='selection_improved' if event['selection']['pass'] else 'selection_not_improved')
                # SPIN's private iterate advances after healthy training, even if this gate rejects it.
                write(directory / 'decision.json', event)
                if event['accepted']:
                    state = copy.deepcopy(event['candidate'])
                    write(output / 'state.json', state)
                events.append(event)
                write(output / 'events.json', events)
                audit = services.evaluate(state, directory / 'audit', rows['audit'])
                curve.append({'iteration': iteration, 'model': state['model'], 'task_success_rate': audit['task_success_rate']})
                write(output / 'audit-curve.json', curve)
            final = services.evaluate(state, output / 'audit-final', rows['audit'])
            report.update(complete=True, status='completed', final_state=state,
                accepted_rounds=sum(e['accepted'] for e in events), audit_success_rate=final['task_success_rate'])
    except Exception as exc:
        report.update(status='aborted', error={'type': type(exc).__name__, 'message': str(exc)})
        raise
    finally:
        report['last_committed_state'] = state
        if services is not None and hasattr(services, 'close_environments'): services.close_environments()
        if backend:
            backend.close()
        if services:
            report.update(costs=services.costs, model_calls=services.costs['model_calls'], training_runs=services.costs['training_runs'])
        write(output / 'summary.json', report)
    return report
