"""Durable V2 model budgets, keyed by formal assets rather than iteration paths.

The controller is the only writer. A dispatched request is never silently bought
again after a crash. Branch trials copy ``model-sessions`` before diverging.
"""
import copy
import math
import time
from pathlib import Path

from common import BASE_MODEL, digest, file_sha256, read_json, write_json
from controller.state_assets import fingerprint
from infra import InfraError, InspectionRequired
from modeling.encoding import ENCODING_VERSION


class ModelSessionIntegrityError(InspectionRequired):
    pass


class ModelBudgetExceeded(ValueError):
    pass


def base_identity(base=None):
    """Seal local immutable-base metadata without re-reading all weight bytes.

Small loading/tokenizer manifests are content hashed; weight identities include
size and mtime. This is an explicit metadata identity, not a weight checksum.
    """
    root = Path(BASE_MODEL if base is None else base)
    if not root.is_dir():
        raise ModelSessionIntegrityError('Immutable base directory is missing')
    manifests, weights = {}, {}
    for p in sorted(root.iterdir()):
        if not p.is_file():
            continue
        if p.suffix in ('.json', '.jinja', '.txt', '.model'):
            manifests[p.name] = file_sha256(p)
        elif p.suffix in ('.safetensors', '.bin'):
            st = p.stat()
            weights[p.name] = {'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}
    if not manifests or not weights:
        raise ModelSessionIntegrityError('Immutable base lacks config or weights')
    return {'scope': 'content-hashed manifests and stat-sealed weights',
            'manifests': manifests, 'weights': weights}


def formal_contract(state, config, model_policy, qualification, base=None):
    # No scheduler parameters, iteration number, generation number, or directory
    # names: scheduler promotion and copied branches must retain budget identity.
    immutable_state = {k: v for k, v in state.items()
                       if k not in ('harness', 'adapter_path', 'data_path', 'model')}
    assets = fingerprint(state)
    if not state.get('adapter_path'):
        immutable_state['base_model_name'] = state['model']
    training = copy.deepcopy(config['training'])
    for key in ('gpu', 'gpu_wait_minutes', 'gpu_min_free_mb', 'gpu_training_reserve_mb'):
        training.pop(key, None)
    # Panel choice is session-specific; partition and scoring contracts are not.
    evaluation = {k: config[k] for k in (
        'partitions', 'partition_manifest', 'robust_gate', 'gate',
        'gate_repeats', 'gate_confirmation_scope', 'context_overflow_policy', 'episode_failure_policy',
        'serving_requirements', 'context_guard', 'user_simulator', 'environment', 'benchmarks',
        'acceptance_alpha', 'acceptance_rule', 'gate_confirm_reruns', 'gate_fresh_baseline',
        'production_temperature', 'eval_temperature', 'max_steps', 'max_errors',
        'task_timeout', 'min_gain', 'max_regression', 'selection_tasks',
        'confidence', 'paired_repeats', 'domains') if k in config}
    partition_identity = None
    if config.get('data'):
        data = Path(config['data'])
        manifest = read_json(data / 'manifest.json')
        checksums = manifest.get('sha256', {})
        if not checksums:
            raise ModelSessionIntegrityError('Partition manifest lacks checksums')
        for name, checksum in checksums.items():
            if Path(name).name != name or file_sha256(data / name) != checksum:
                raise ModelSessionIntegrityError('Partition asset changed: ' + str(name))
        partition_identity = {'manifest_sha256': file_sha256(data / 'manifest.json'),
                              'files': checksums}
    from controller.assistance_protocol import is_v4
    return {**({'protocol_version': 4} if is_v4(config) else {}), 'schema_version': 2, 'formal_state': immutable_state,
            'encoding_version': ENCODING_VERSION,
            'encoder_sha256': file_sha256(Path(__file__).resolve().parents[1] / 'modeling' / 'encoding.py'),
            'assets': assets, 'base': base_identity(base), 'training': training,
            'recipe_space': copy.deepcopy(model_policy['recipe_space']),
            'qualification': copy.deepcopy(qualification), 'evaluation': evaluation,
            'partition': partition_identity,
            'training_seed': config.get('model_training_seed', config['seed']),
            'trainer_sha256': file_sha256(Path(__file__).resolve().parents[1] / 'modeling' / 'train.py'),
            'initializer_sha256': file_sha256(Path(__file__).resolve().parents[1] / 'modeling' / 'initialization.py')}


class LegacyModelSession:
    """Two logical trainings and one Teacher event per formal context.

All proposal and training stages have content-checked receipts. Unfinished work
fails closed. A caller may explicitly recover a training only from its validated
completed artifacts; no generic compute retry is permitted.
    """
    def __init__(self, run_root, contract, session_contract, limits):
        self.contract = copy.deepcopy(contract)
        self.formal_sha = digest(contract)
        self.session_contract = copy.deepcopy(session_contract)
        self.session_sha = digest({'formal': self.formal_sha, **session_contract})
        self.root = Path(run_root) / 'model-sessions' / 'contexts' / self.formal_sha
        self.path = self.root / 'budget.json'
        self.session_root = self.root / 'sessions' / self.session_sha
        self.limits = copy.deepcopy(limits)
        for key in ('max_trainings', 'max_teacher_events', 'max_train_seconds'):
            v = limits[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError('Finite positive Model session limit required: ' + key)
        self._open()

    def _open(self):
        if self.path.exists():
            doc = read_json(self.path)
            if doc['formal_contract'] != self.contract or doc['limits'] != self.limits:
                raise ModelSessionIntegrityError('Model formal contract or budget changed')
            if doc['session_sha256'] != self.session_sha:
                raise ModelBudgetExceeded('Model context already has a frozen session; new probes do not reset it')
            # Re-entering the exact session may replay completed receipts (e.g.
            # an outer service outage). Closing forbids buying new stages.
            return
        self._save({'schema_version': 2, 'formal_context_sha256': self.formal_sha,
                    'formal_contract': self.contract, 'session_sha256': self.session_sha,
                    'session_contract': self.session_contract, 'limits': self.limits,
                    'closed': False, 'stages': {}, 'created_at': time.time()})

    def _read(self):
        return read_json(self.path)

    def _save(self, doc):
        write_json(self.path, doc)

    def remaining(self):
        stages = self._read()['stages'].values()
        training = [s for s in stages if s['kind'] == 'training']
        teacher = [s for s in stages if s['kind'] == 'teacher']
        return {'logical_trainings': self.limits['max_trainings'] - len(training),
                'teacher_events': self.limits['max_teacher_events'] - len(teacher),
                'process_launches': self.limits.get('max_process_launches', 2) - len(training),
                'train_seconds': self.limits['max_train_seconds'] - sum(
                    s.get('wall_seconds', s.get('reserved_seconds', 0)) for s in training)}

    def stage(self, name, kind, request, compute, reserved_seconds=0, recover=None):
        doc = self._read()
        signature = digest(request)
        old = doc['stages'].get(name)
        directory = self.session_root / name
        result_path = directory / 'result.json'
        if old:
            if old['request_sha256'] != signature or old['kind'] != kind:
                raise ModelSessionIntegrityError('Model stage request changed: ' + name)
            if old['status'] == 'completed':
                if not result_path.is_file() or file_sha256(result_path) != old['result_sha256']:
                    raise ModelSessionIntegrityError('Model stage result changed: ' + name)
                return read_json(result_path)
            if recover is None:
                raise ModelSessionIntegrityError('Interrupted Model stage needs explicit recovery: ' + name)
            # recover must independently validate an already-finished subprocess;
            # it is not permitted to launch a new logical training request.
            result = recover()
            if result is None:
                raise ModelSessionIntegrityError('No verified completed training to recover: ' + name)
            old['recovered_from_artifacts'] = True
        else:
            if doc.get('closed'):
                raise ModelBudgetExceeded('Model context session has already ended')
            remaining = self.remaining()
            if kind == 'training':
                if (remaining['logical_trainings'] <= 0 or remaining['process_launches'] <= 0
                        or remaining['train_seconds'] < reserved_seconds):
                    raise ModelBudgetExceeded('Model context training budget exhausted')
            if kind == 'teacher' and remaining['teacher_events'] <= 0:
                raise ModelBudgetExceeded('Model context Teacher budget exhausted')
            old = {'kind': kind, 'request_sha256': signature, 'status': 'reserved',
                   'reserved_seconds': reserved_seconds, 'reserved_at': time.time()}
            doc['stages'][name] = old
            write_json(directory / 'request.json', request)
            self._save(doc)
            old.update(status='started', started_at=time.time())
            self._save(doc)
            started = time.monotonic()
            try:
                result = compute()
            except BaseException as exc:
                old.update(status='interrupted', wall_seconds=time.monotonic() - started,
                           error_type=type(exc).__name__, error=str(exc)[:600])
                self._save(doc)
                raise
            old['wall_seconds'] = time.monotonic() - started
        write_json(result_path, result)
        old.update(status='completed', result_sha256=file_sha256(result_path))
        # Never replace a partially spent reservation by zero after recovery.
        if old.get('recovered_from_artifacts'):
            old['wall_seconds'] = max(old.get('wall_seconds', 0),
                                      result.get('info', {}).get('train_seconds') or 0)
        usage = [r.get('usage', {}) for r in result.get('records', [])]
        old['cost'] = {'prompt_tokens': sum(u.get('prompt_tokens', 0) for u in usage),
                       'completion_tokens': sum(u.get('completion_tokens', 0) for u in usage),
                       'proposal_calls': len(usage),
                       'usage_complete': all('prompt_tokens' in u and 'completion_tokens' in u for u in usage)}
        if kind == 'training':
            info = result.get('info', {})
            old['cost'].update(logical_trainings=1,
                process_launches=info.get('process_launches', 1),
                train_seconds=info.get('train_seconds'), train_steps=info.get('train_steps'),
                gpu_seconds_upper_bound=old.get('wall_seconds', old.get('reserved_seconds')))
        self._save(doc)
        return result

    def close(self, reason):
        doc = self._read()
        doc.update(closed=True, stop_reason=reason)
        self._save(doc)

    def snapshot(self):
        doc = self._read()
        return {'formal_context_sha256': self.formal_sha,
                'session_sha256': self.session_sha, 'remaining': self.remaining(),
                'stages': copy.deepcopy(doc['stages']), 'closed': doc['closed']}


class MultiModelSession(LegacyModelSession):
    """Separate immutable sessions sharing a context-wide, non-resettable budget."""
    def _open(self):
        self.context_path = self.path
        expected = {'schema_version': 4, 'formal_contract': self.contract, 'limits': self.limits}
        if self.context_path.exists():
            if read_json(self.context_path) != expected:
                raise ModelSessionIntegrityError('Context contract changed')
        else:
            write_json(self.context_path, expected)
        self.path = self.session_root / 'budget.json'
        if not self.path.exists():
            prior = list(self.root.glob('sessions/*/budget.json'))
            if any(not read_json(p).get('closed') for p in prior):
                raise ModelSessionIntegrityError('Resume the unfinished session before opening another')
            if len(prior) >= self.limits['max_trainings']:
                raise ModelBudgetExceeded('Context session dispatch budget exhausted')
            if self.remaining()['logical_trainings'] <= 0:
                raise ModelBudgetExceeded('Context training budget exhausted')
        super()._open()

    def remaining(self):
        stages = [s for path in self.root.glob('sessions/*/budget.json')
                    for s in read_json(path)['stages'].values()]
        training = [s for s in stages if s['kind']=='training']
        return {'logical_trainings': self.limits['max_trainings']-len(training),
                'teacher_events':self.limits['max_teacher_events']-sum(s['kind']=='teacher' for s in stages),
                'process_launches':self.limits.get('max_process_launches',2)-sum(
                    max(1,s.get('cost',{}).get('process_launches',1) or 1) for s in training),
                'train_seconds':self.limits['max_train_seconds']-sum(
                    (s.get('wall_seconds',0) if s.get('status')=='completed' else max(s.get('wall_seconds',0),s.get('reserved_seconds',0))) for s in training)}


class ModelSession:
    def __new__(cls, run_root, contract, session_contract, limits):
        implementation = MultiModelSession if contract.get('protocol_version')==4 else LegacyModelSession
        return implementation(run_root,contract,session_contract,limits)


def scheduling_availability(run_root, state, config, model_policy, qualification):
    """An existing context belongs to its original session, not a new iteration.

    Resume uses its prepared iteration and bypasses fresh operator selection.
    A changed accepted H/D/M state creates a different formal context.
    """
    contexts = Path(run_root) / 'model-sessions' / 'contexts'
    if not contexts.exists():
        return {'available': True, 'reason': 'no_prior_context'}
    contract = formal_contract(state, config, model_policy, qualification)
    path = contexts / digest(contract) / 'budget.json'
    if not path.exists():
        return {'available': True, 'reason': 'new_formal_context'}
    doc = read_json(path)
    if doc.get('formal_contract') != contract:
        raise ModelSessionIntegrityError('Model scheduling ledger identity changed')
    if contract.get('protocol_version') == 4:
        sessions = [read_json(p) for p in path.parent.glob('sessions/*/budget.json')]
        if any(not s.get('closed') for s in sessions):
            return {'available': False, 'reason': 'unfinished_session_requires_resume'}
        stages = [s for doc in sessions for s in doc['stages'].values() if s['kind']=='training']
        limits = doc['limits']
        remaining = limits['max_trainings']-len(stages)
        seconds = limits['max_train_seconds']-sum((s.get('wall_seconds',0) if s.get('status')=='completed' else max(s.get('wall_seconds',0),s.get('reserved_seconds',0))) for s in stages)
        launches = limits.get('max_process_launches',2)-sum(max(1,s.get('cost',{}).get('process_launches',1) or 1) for s in stages)
        from operators.model_rsi import training_wall_seconds
        ready = remaining > 0 and launches > 0 and seconds >= training_wall_seconds(config['training']) and len(sessions) < limits['max_trainings']
        return {'available': ready, 'reason': 'context_budget_available' if ready else 'context_budget_exhausted',
                'remaining_trainings': remaining, 'remaining_train_seconds': seconds}
    return {'available': False, 'reason': 'formal_context_already_has_session',
            'closed': doc.get('closed', False), 'session_sha256': doc.get('session_sha256'),
            'note': 'Resume the original iteration; a new iteration cannot reset its budget.'}
