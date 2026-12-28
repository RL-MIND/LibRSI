"""Bounded LoRA candidate training from the immutable base or the latest accepted adapter."""
import json
import math
import os
import sys
import shutil
import time
from pathlib import Path

import httpx

from common import (BASE_MODEL, BASE_MODEL_NAME, PROJECT, digest, file_sha256,
                    read_json, write_json)
from infra import InfraError, InspectionRequired, looks_like_infra, wait_for_gpu
from modeling import client as model_client
from modeling.device import memory_requirement
from modeling.encoding import ENCODING_VERSION
from strategies.model_policy import qualify

TRACE_PYTHON = os.environ.get('DECICO_RSI_TRAIN_PY', sys.executable)


class EffectiveDataRejected(RuntimeError):
    def __init__(self, recipe, diagnostics):
        if diagnostics.get('failure_code') == 'sample_encoding_error':
            raise InspectionRequired('Training sample encoding failed; inspect tokenizer/template contract')
        self.recipe, self.diagnostics = recipe, diagnostics
        super().__init__('needs_data: ' + str(diagnostics.get('failure_code', 'effective_data_rejected'))
                         + '; deficits=' + json.dumps(diagnostics.get('deficits', {}), sort_keys=True))


def training_wall_seconds(training):
    """A sealed, finite process cap, including the child's device wait."""
    hours = training.get('max_training_hours', 6)
    wait = training.get('gpu_wait_minutes', 30)
    if (isinstance(hours, bool) or not isinstance(hours, (int, float))
            or not math.isfinite(hours) or hours <= 0
            or isinstance(wait, bool) or not isinstance(wait, (int, float))
            or not math.isfinite(wait) or wait < 0):
        raise ValueError('Training wall budget must be finite and positive; GPU wait nonnegative')
    return hours * 3600 + wait * 60


def verified_training_result(train_out, adapter_dir):
    """Cache reuse requires the exact trained weights, not just a marker."""
    try:
        result = read_json(Path(train_out) / 'result.json')
        adapter = result['adapter']
        expected = adapter['sha256']
        if (Path(adapter['path']).resolve() != Path(adapter_dir).resolve()
                or not {'adapter_config.json', 'adapter_model.safetensors'} <= set(expected)):
            raise ValueError('adapter identity or required hashes missing')
        for name, checksum in expected.items():
            path = Path(adapter_dir) / name
            if (Path(name).name != name or path.is_symlink()
                    or file_sha256(path) != checksum):
                raise ValueError('adapter artifact changed: ' + name)
        return result
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise InspectionRequired(f'Training artifact integrity failure: {exc}') from exc


def adapter_root():
    from project_paths import adapter_directory
    root = adapter_directory()
    root.mkdir(parents=True, exist_ok=True)
    return root


# The recipe dimensions are an invariant of the operator's identity (protected).
# policy_state['model'].recipe_space holds the value grid (mutable).
_RECIPE_KEYS = ['epochs', 'learning_rate', 'effective_batch_size', 'data_mixture']

# The seed system prompt; policy.defaults copies it into a fresh policy_state
# so seeding reproduces the pre-policy behaviour byte-for-byte.
_DERIVE_SYSTEM = (
    'You are the training-recipe strategist of an RSI loop on a '
    'BFCL function-call agent. You receive the failure diagnosis, the '
    'current recipe, the recipe search space, and the FULL history of tried '
    'recipes with their training health and selection-gate outcomes. Derive '
    'the next recipe. Reply with ONLY a JSON object: {"recipe": {...exactly '
    'the space keys...}, "rationale": str, "evidence_refs": [failure types '
    'or history entries you relied on]}. Hard rules: (1) change EXACTLY ONE '
    'parameter vs the current recipe; (2) the recipe must differ from every '
    'tried one; (3) values must come from the search space; (4) data_mixture '
    '"failure_weighted" oversamples pool entries whose failure labels match '
    'the current top failure types — use it when the diagnosis is dominated '
    'by one or two failure types, and say so).')


def _recipe_of(entry):
    """History entries are {'recipe': {...}, ...} post-r8; legacy entries are
    bare recipe dicts. Missing data_mixture means 'uniform'. Returns None for
    entries that never got a recipe (eligibility/derivation failures)."""
    recipe = entry.get('recipe') if isinstance(entry, dict) and 'recipe' in entry \
        else entry
    if not recipe:
        return None
    return recipe if 'failure_weight' in recipe else {**{'data_mixture': 'uniform'}, **recipe}


def _dimensional_change(base, candidate, recipe_space, one_dim_only):
    """The keys that differ and are inside the grid. Returns None for an empty
    or (when one_dim_only holds) a multi-dimensional change. one_dim_only is a
    mutable policy field: a revision may relax the one-dimension discipline to
    a coarser search at the cost of muddier attribution."""
    if 'failure_weight' in recipe_space:
        from modeling.recipe_space import validate_candidate
        try:
            validate_candidate(candidate, base, recipe_space, [])
            return [k for k in recipe_space if candidate[k] != base[k]]
        except ValueError:
            return None
    diff = [k for k in _RECIPE_KEYS if candidate.get(k) != base.get(k)]
    if not diff or (one_dim_only and len(diff) != 1):
        return None
    for k in diff:
        if candidate.get(k) not in recipe_space.get(k, []):
            return None
    return diff


def _grid_fallback(current, recipe_space, history, ladder):
    """Deterministic ladder over the policy's fallback order, the pre-r8
    _next_recipe behaviour; the order itself is now a mutable policy field."""
    if 'failure_weight' in recipe_space:
        from modeling.recipe_space import available_candidate
        return available_candidate(current, recipe_space, history)
    tried = {digest(r) for r in map(_recipe_of, history) if r}
    base = {k: current[k] for k in _RECIPE_KEYS}
    for key in ladder:
        for value in recipe_space.get(key, []):
            candidate = {**base, key: value}
            if digest(candidate) not in tried and value != base[key]:
                return candidate
    return None


def derive_recipe(current, recipe_space, history, diagnosis, model,
                  model_policy):
    """(recipe, record) — derive the next recipe from the failure diagnosis
    plus the full attempt history, under the current model proposal policy.

    The LLM proposes, using the policy's system prompt; hard validators enforce
    the (optionally one-dimension) rule, the space membership, and the
    no-retried-fingerprint rule. Malformed or non-compliant answers fall back
    to the deterministic ladder (marked, so nobody mistakes the fallback for a
    model decision).
    """
    derive_system = model_policy['derive_system']
    ladder = list(model_policy['fallback_ladder'])
    one_dim_only = bool(model_policy.get('one_dim_only', True))
    base = {k: current[k] if k in current else 'uniform'
            for k in _RECIPE_KEYS}
    tried = {digest(r) for r in map(_recipe_of, history) if r}
    history_view = []
    for i, entry in enumerate(history):
        item = {'#': i, 'recipe': _recipe_of(entry)}
        if item['recipe'] is None:
            item['recipe'] = '(failed before recipe selection)'
        if isinstance(entry, dict):
            for k in ('health', 'gate', 'local', 'invalid', 'evidence_scope'):
                if entry.get(k) is not None:
                    item[k] = entry[k]
        history_view.append(item)
    counts = (diagnosis or {}).get('counts') or {}
    payload = json.dumps(
        {'current_recipe': base, 'recipe_space': recipe_space,
         'diagnosis': {'counts': counts,
                       'summary': (diagnosis or {}).get('summary', '')},
         'recipe_history': history_view}, ensure_ascii=False)
    records = []
    try:
        value, records = model_client.structured(
            derive_system, payload,
            required=['recipe', 'rationale', 'evidence_refs'], model=model)
        recipe = value.get('recipe') if isinstance(value, dict) else None
        candidate = {**base, **{k: recipe.get(k) for k in _RECIPE_KEYS}} \
            if isinstance(recipe, dict) else None
        changed = candidate and _dimensional_change(base, candidate,
                                                    recipe_space, one_dim_only)
        if candidate and changed and digest(candidate) not in tried:
            return candidate, {'source': 'llm', 'changed': changed,
                               'rationale': value.get('rationale'),
                               'evidence_refs': value.get('evidence_refs'),
                               'llm_records': len(records)}
    except (ValueError, TypeError, KeyError):
        pass
    fallback = _grid_fallback(base, recipe_space, history, ladder)
    if fallback is None:
        return None, {'source': 'exhausted'}
    return fallback, {'source': 'deterministic_fallback',
                      'changed': [k for k in ladder if fallback[k] != base[k]][:1]}



def validate_recipe(recipe, current, recipe_space, history, one_dim=True):
    if 'failure_weight' in recipe_space:
        from modeling.recipe_space import validate_candidate
        return validate_candidate(recipe, current, recipe_space, history)
    if not isinstance(recipe, dict) or set(recipe) != set(_RECIPE_KEYS):
        raise ValueError('Recipe requires exactly the four supported dimensions')
    if any(type(recipe[k]) not in (int, float) or isinstance(recipe[k], bool)
           or not math.isfinite(recipe[k]) for k in ('learning_rate', 'epochs', 'effective_batch_size')):
        raise ValueError('Recipe numeric fields must be finite numbers, not booleans')
    if type(recipe['epochs']) is not int or type(recipe['effective_batch_size']) is not int:
        raise ValueError('Epochs and batch size must be integers')
    if any(recipe[k] not in recipe_space[k] for k in _RECIPE_KEYS):
        raise ValueError('Recipe outside the sealed search space')
    if not _dimensional_change(current, recipe, recipe_space, one_dim):
        raise ValueError('Recipe must change exactly one dimension from the formal recipe')
    if digest(recipe) in {digest(r) for r in map(_recipe_of, history) if r}:
        raise ValueError('Recipe already tried on this pool')
    return recipe


def derive_strict(current, recipe_space, history, diagnosis, model, model_policy):
    from controller.advice_evidence import diagnosis_view
    payload = {'current_recipe': current, 'recipe_space': recipe_space,
               'recipe_history': history, 'diagnosis': diagnosis_view(diagnosis)}
    records = []
    for attempt in range(2):
        try:
            value, generated = model_client.structured(model_policy['derive_system'],
                json.dumps(payload, ensure_ascii=False), ['recipe', 'rationale', 'evidence_refs'],
                attempts=1, model=model)
            records.extend(generated)
            if not isinstance(value, dict):
                raise ValueError('Recipe proposal must be an object')
            recipe = validate_recipe(value.get('recipe'), current, recipe_space, history)
            if not isinstance(value.get('rationale'), str) or not value['rationale'].strip():
                raise ValueError('Missing recipe rationale')
            refs = value.get('evidence_refs')
            allowed = {'current_recipe', 'recipe_space', 'recipe_history', *(diagnosis.get('counts') or {})}
            allowed.update(str(i) for i in range(len(history)))
            if not isinstance(refs, list) or not refs or any(str(r) not in allowed for r in refs):
                raise ValueError('Cite a diagnosis count, recipe_history, history index, current_recipe or recipe_space')
            return recipe, {'source': 'student_initial', 'rationale': value['rationale'],
                            'evidence_refs': refs, 'records': records}
        except ValueError as exc:
            records.extend(getattr(exc, 'records', []))
            payload['repair'] = str(exc)
    failure = ValueError('Invalid Student recipe after two attempts; no grid fallback')
    failure.records = records
    raise failure


def _failure_priorities(diagnosis, top=2):
    counts = (diagnosis or {}).get('counts') or {}
    return [t for t, _ in sorted(counts.items(), key=lambda kv: -kv[1])][:top]


def _pick_gpu(config):
    """(gpu_index, note) — explicit config/env pin, else most-free GPU."""
    request = os.environ.get('DECICO_RSI_TRAIN_GPU') \
        or config.get('training', {}).get('gpu')
    settings = config.get('training', {})
    min_free = memory_requirement(BASE_MODEL,
        int(settings.get('gpu_min_free_mb', 60000)),
        int(settings.get('gpu_training_reserve_mb', 8192)))
    wait_minutes = int(config.get('training', {}).get('gpu_wait_minutes', 30))
    if request not in (None, '', 'auto'):
        return wait_for_gpu(min_free_mib=min_free, wait_minutes=wait_minutes,
                            gpu_index=int(request), log=print), 'pinned'
    return wait_for_gpu(min_free_mib=min_free, wait_minutes=wait_minutes,
                        log=print), 'auto'


def run(state, pool_path, config, output, iteration, recipe_history,
        diagnosis=None, model_policy=None, qualification=None, training_role="model",
        recipe_proposal=None, strict=False, failure_priorities=None,
        allow_launch=True, context_identity=None, supervision_role=None):
    """Returns (candidate_state, summary). candidate['model'] = adapter name.

    model_policy is policy_state['model'] (the operator's proposal policy);
    qualification is the scheduler policy's qualification thresholds (so a
    meta revision to the thresholds applies to this internal re-check too,
    not only to rsi_loop's eligibility filter). It is required; rsi_loop
    always passes both.
    """
    from modeling.student import assert_runtime
    assert_runtime(config)
    if training_role not in ('data', 'model'):
        raise ValueError('training_role must be data or model')
    if supervision_role not in (None, 'rerest_student', 'rerest_reflector', 'toolgrad_student'):
        raise ValueError('Unknown supervision role')
    wall_seconds = training_wall_seconds(config['training'])
    from modeling.initialization import resolve as resolve_initialization, verify as verify_initialization
    initialization = resolve_initialization(state, config['training'])
    if training_role == 'model':
        accepted_pool = state.get('data_path')
        if not accepted_pool or not Path(accepted_pool).is_file():
            raise ValueError('Model-RSI requires an accepted training pool; use Data-RSI first')
        if file_sha256(accepted_pool) != file_sha256(pool_path):
            raise ValueError('Model-RSI must freeze the accepted training pool')
    from project_paths import output_path
    output = output_path(output, label='model training run')
    output.mkdir(parents=True, exist_ok=True)
    samples = [json.loads(line) for line in open(pool_path) if line.strip()]
    if any(s.get('origin') == 'toolgrad_student' for s in samples):
        if supervision_role == 'rerest_reflector':
            raise ValueError('Reflector training cannot consume ToolGrad Student data')
        from librsi.operators.toolgrad_samples import validate_sample as validate_toolgrad
        for sample in samples:
            if sample.get('origin') == 'toolgrad_student':
                validate_toolgrad(sample)
        # External synthetic data has no BFCL category/correction quotas.
        # Preserve the frozen pool and recipe for downstream Model-RSI.
        import copy
        config = copy.deepcopy(config)
        domains = sorted({s['task']['domain'] for s in samples})
        config['training']['source_weights'] = {d: 1 / len(domains) for d in domains}
        supervision_role = 'toolgrad_student'
    elif any(s.get('origin') == 'rerest_student' for s in samples):
        if supervision_role not in (None, 'rerest_student'):
            raise ValueError('Re-ReST Student data cannot enter another supervision branch')
        from librsi.operators.rerest_samples import validate_sample as validate_rerest
        for sample in samples:
            if sample.get('origin') == 'rerest_student':
                validate_rerest(sample, role='student')
            elif sample.get('origin') == 'rerest_reflector':
                raise ValueError('Reflector and Student supervision must remain separate')
        # Downstream hyperparameter search retains the accepted Re-ReST pool's
        # supervision contract. DeciCo synthetic/correction quotas do not apply.
        import copy
        config = copy.deepcopy(config)
        domains = sorted({s['task']['domain'] for s in samples})
        config['training']['source_weights'] = {d: 1 / len(domains) for d in domains}
        supervision_role = 'rerest_student'
    manifest = Path(pool_path).parent / 'snapshot-manifest.json'
    if manifest.is_file():
        from learning.snapshot import verify
        verify(pool_path, manifest)
    q = qualification if qualification is not None else config['qualification']
    qualification = qualify(samples, q['min_samples'], q['min_tasks'],
                             q['min_domains'], q['min_failure_types'])
    write_json(output / 'qualification.json', qualification)
    if not qualification['qualified']:
        raise ValueError(f"model operator not eligible: {qualification}")
    current_recipe = state.get('recipe') or config['training']
    pool_sha = file_sha256(pool_path)
    recipe_space = model_policy['recipe_space']
    # Recipe duplication is scoped to the actual training data. New data
    # must not be prevented from training by an old pool's exhausted recipes.
    matching_history = [h for h in recipe_history
                        if h.get('pool_sha256') == pool_sha]
    # The derivation is journaled: an infra retry inside this iteration must
    # re-use the SAME recipe (a fresh LLM call is not guaranteed to agree).
    from controller.stage_journal import run_once
    reference = {k: current_recipe.get(k, 'uniform') for k in (recipe_space if 'failure_weight' in recipe_space else _RECIPE_KEYS)}
    priorities = (_failure_priorities(diagnosis, top=model_policy.get('failure_priorities_top', 2))
                  if failure_priorities is None else list(failure_priorities))
    def choose_recipe():
        if training_role == 'data':
            return reference, {'source': 'fixed_data_recipe'}
        if recipe_proposal is not None:
            recipe = validate_recipe(recipe_proposal['recipe'], reference, recipe_space, matching_history)
            return recipe, recipe_proposal['derivation']
        if strict:
            return derive_strict(reference, recipe_space, matching_history, diagnosis or {},
                                 state['model'], model_policy)
        return derive_recipe(current_recipe, recipe_space, matching_history,
                             diagnosis, model=state['model'], model_policy=model_policy)
    recipe, derivation = run_once(
        output / 'stages' / 'recipe',
        {'state_digest': digest(state), 'pool_sha256': pool_sha, 'training_role': training_role,
         'history_digest': digest(recipe_history),
         'diagnosis_digest': digest(diagnosis),
         'policy_digest': digest(model_policy), 'proposal': recipe_proposal,
         'strict': strict, 'failure_priorities': priorities}, choose_recipe)
    if recipe is None:
        raise ValueError('recipe space exhausted')
    if training_role == 'model' and not _dimensional_change(
            {k: current_recipe.get(k, 'uniform') for k in (recipe_space if 'failure_weight' in recipe_space else _RECIPE_KEYS)}, recipe,
            recipe_space, bool(model_policy.get('one_dim_only', True))):
        raise ValueError('Model-RSI requires a real recipe change')
    write_json(output / 'operator-contract.json', {
        'operator': training_role, 'initialization': initialization,
        'pool_sha256': pool_sha, 'input_recipe': {k: current_recipe.get(k, 'uniform') for k in (recipe_space if 'failure_weight' in recipe_space else _RECIPE_KEYS)},
        'candidate_recipe': recipe, 'harness': state['harness'],
        'frozen_surface': 'recipe' if training_role == 'data' else 'training_pool',
        'training_pool_path': str(pool_path)})
    write_json(output / 'derivation.json', derivation)
    train_seed = config.get('model_training_seed', config['seed']) if context_identity is not None else config['seed']
    progress_path = Path(pool_path).parent / 'progress.json'
    initial_ids = []
    if training_role == 'data':
        progress = read_json(progress_path) if progress_path.is_file() else {}
        initial_ids = progress.get('initial_ids')
        if not isinstance(initial_ids, list) or any(not isinstance(sid, str) for sid in initial_ids):
            raise InspectionRequired('Missing original Data preparation sample IDs; cannot verify new-data eligibility')
    effective_contract = {'qualification': q, 'bfcl_only': config['bfcl_only'],
        'data_training': {'min_new_verified_train_samples':
            config['data_training']['min_new_verified_train_samples'] if training_role == 'data' else 0},
        'initial_ids': initial_ids, 'training_role': training_role}
    if config.get('protocol') == 'operator-v1':
        effective_contract['validation_groups'] = config.get('_operator_v1_validation_groups')
    from benchmarks.training_transition import load as load_transition
    transition = load_transition(pool_path) if supervision_role is None else None
    if transition:
        effective_contract['training_transition'] = transition
    if supervision_role is not None:
        effective_contract['supervision_role'] = supervision_role
    effective_contract_path = output / 'effective-data-contract.json'
    request = {'effective_data_contract': effective_contract, 'base': str(BASE_MODEL), 'initialization': initialization, 'pool_sha256': pool_sha, 'recipe': recipe,
               'encoding_version': ENCODING_VERSION,
               'encoder_sha256': file_sha256(PROJECT / 'modeling' / 'encoding.py'),
               'trainer_sha256': file_sha256(PROJECT / 'modeling' / 'train.py'),
               'trainer_components_sha256': {n:file_sha256(PROJECT/'modeling'/n) for n in ('chunked_loss.py','training_checkpoint.py')},
               'initializer_sha256': file_sha256(PROJECT / 'modeling' / 'initialization.py'),
               'seed': train_seed, 'training_config': config['training'],
               'failure_priorities': priorities}
    if context_identity is not None:
        request['formal_context_sha256'] = context_identity
    previous_request = output / 'request.json'
    if previous_request.exists() and read_json(previous_request) != request:
        raise InspectionRequired('training request changed; refusing cache reuse or relaunch')
    if effective_contract_path.exists() and read_json(effective_contract_path) != effective_contract:
        raise InspectionRequired('Effective data qualification contract changed')
    write_json(effective_contract_path, effective_contract)
    write_json(output / 'request.json', request)
    train_out = output / 'training'
    # Include the campaign/output identity and exact training request so
    # concurrent or subsequent runs cannot overwrite an accepted adapter.
    adapter_name = f'rsi-cand-{digest(str(output.resolve()))[:12]}-{digest(request)[:12]}-iter{iteration:03d}'
    adapter_dir = adapter_root() / adapter_name
    marker = train_out / 'completed-request.sha256'
    marker_ok = (marker.exists() and marker.read_text().strip() == digest(request)
                 and (adapter_dir / 'adapter_config.json').exists())

    # A completed child can be recovered even if the parent died before its
    # completion marker. No unknown or interrupted child is dispatched twice.
    process_path = output / 'train-process.json'
    if not marker_ok and (train_out / 'result.json').exists() and process_path.exists():
        process = read_json(process_path)
        if process.get('returncode') == 0 and process.get('request_sha256') == digest(request):
            verified_training_result(train_out, adapter_dir)
            marker.write_text(digest(request) + '\n')
            marker_ok = True
    resume_receipt = None
    if not marker_ok:
        from controller.training_recovery import authorized_resume
        resume_receipt = authorized_resume(output, request)
        health_path = train_out / 'health-rejection.json'
        data_rejection = train_out / 'data-rejection.json'
        if process_path.exists():
            process = read_json(process_path)
            if process.get('request_sha256') != digest(request):
                raise InspectionRequired('Training process identity changed')
            if process.get('returncode', 0) > 0 and not process.get('timed_out'):
                if data_rejection.exists():
                    raise EffectiveDataRejected(recipe, read_json(data_rejection))
                if health_path.exists():
                    health = read_json(health_path)
                    if health.get('failure_code') in ('nonfinite_loss', 'nonfinite_gradient',
                            'adapter_not_updated', 'validation_regression'):
                        from controller.assistance_protocol import TrainingHealthRejected
                        raise TrainingHealthRejected(recipe, health)
        if not allow_launch or ((output / 'train-process-started.json').exists() and not resume_receipt):
            raise InspectionRequired('Training already dispatched or recovery lacks verified completion; no relaunch')
        from modeling.training_resource import training_resource
        with training_resource(output) as register_training_child:
            gpu, gpu_source = _pick_gpu(config)
            from project_paths import child_environment
            env = child_environment()
            env['CUDA_VISIBLE_DEVICES'] = str(gpu)
            cmd = [TRACE_PYTHON, str(PROJECT / 'modeling' / 'train.py'),
                   '--base', str(BASE_MODEL), '--pool', pool_path,
                   '--output', str(train_out),
                   '--adapter-out', str(adapter_dir),
                   '--gpu-min-free-mb', str(config['training'].get('gpu_min_free_mb', 60000)),
                   '--gpu-training-reserve-mb', str(config['training'].get('gpu_training_reserve_mb', 8192)),
                   '--gpu-wait-minutes', str(config['training'].get('gpu_wait_minutes', 30)),
                   '--lora-rank', str(config['training'].get('lora_rank', 16)),
                   '--lora-alpha', str(config['training'].get('lora_alpha', 32)),
                   '--lora-dropout', str(config['training'].get('lora_dropout', 0.05)),
                   '--lr', str(recipe['learning_rate']),
                   '--batch', str(recipe['effective_batch_size']),
                   '--epochs', str(recipe.get('epochs', 1)),
                   '--max-steps', str(recipe.get('max_steps', 0)),
                   '--failure-weight', str(recipe.get('failure_weight', 2.0)),
                   '--warmup-ratio', str(config['training']['warmup_ratio']),
                   '--max-length', str(config['training'].get('max_length', 8192)),
                   '--max-val-loss-increase',
                   str(config['training']['max_validation_loss_increase']),
                   '--data-mixture', str(recipe.get('data_mixture', 'failure_weighted' if 'failure_weight' in recipe else 'uniform')),
                   '--failure-priorities', ','.join(priorities),
                   '--seed', str(train_seed),
                   '--source-weights', json.dumps(training_source_weights(config, recipe))]
            cmd.extend(['--initialization-json', json.dumps(initialization, sort_keys=True),
                        '--effective-data-contract', str(effective_contract_path)])
            if resume_receipt:
                cmd.extend(['--resume-checkpoint', resume_receipt['checkpoint']])
            process_launches = resume_receipt['process_launches'] if resume_receipt else 1
            # posix_spawn + file log + polling waitpid: spawning a subprocess with
            # fork() from this heavily-threaded controller deadlocked once (83 threads
            # stuck on one futex, child gone, pipes never closed); posix_spawn is
            # multithread-safe by construction and the file log avoids pipe drainage.
            log_path = output / 'train-process.log'
            write_json(output / 'train-process-started.json', {
                'request_sha256': digest(request), 'status': 'reserved',
                'process_launches': process_launches, 'started_at': time.time(), 'gpu': gpu})
            if resume_receipt:
                from controller.training_recovery import mark_dispatched
                mark_dispatched(output, resume_receipt)
            with open(log_path, 'ab' if resume_receipt else 'wb') as logf, open(os.devnull, 'rb') as devnull:
                pid = os.posix_spawn(
                    cmd[0], cmd, env,
                    file_actions=[(os.POSIX_SPAWN_DUP2, devnull.fileno(), 0),
                                  (os.POSIX_SPAWN_DUP2, logf.fileno(), 1),
                                  (os.POSIX_SPAWN_DUP2, logf.fileno(), 2)])
            try:
                register_training_child(pid)
                deadline = time.monotonic() + wall_seconds
                timed_out = False
                while True:
                    waited, status = os.waitpid(pid, os.WNOHANG)
                    if waited == pid:
                        returncode = os.waitstatus_to_exitcode(status)
                        break
                    if time.monotonic() > deadline:
                        os.kill(pid, 9)
                        os.waitpid(pid, 0)
                        returncode = -9
                        timed_out = True
                        break
                    time.sleep(5)
            except BaseException:
                # A failed handoff registration or interrupted wait must not
                # leave a live trainer overlapping the restored Teacher.
                try:
                    os.kill(pid, 9)
                except ProcessLookupError:
                    pass
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass
                raise
            log_text = log_path.read_text(errors='replace') if log_path.exists() else ''
            write_json(output / 'train-process.json',
                       {'returncode': returncode, 'gpu': gpu, 'gpu_source': gpu_source,
                        'timed_out': timed_out, 'wall_seconds': wall_seconds,
                        'actual_wall_seconds': max(0.0, time.monotonic() - (deadline - wall_seconds)),
                        'request_sha256': digest(request), 'process_launches': process_launches,
                        'log_tail': log_text[-8000:][-4000:]})
        if timed_out or returncode < 0:
            raise InspectionRequired('Training subprocess interrupted: '
                             f'returncode={returncode}, timed_out={timed_out}, '
                             f'wall_seconds={wall_seconds}; no candidate quality verdict')
        if returncode != 0 or not (adapter_dir / 'adapter_config.json').exists():
            tail = log_text[-600:]
            # 修改A1: infrastructure casualties are InfraError, not candidate
            # verdicts. An empty log with a nonzero rc never started (spawn/env
            # failure) — also infra.
            if looks_like_infra(log_text) or (returncode != 0 and not log_text.strip()):
                raise InfraError('training subprocess failed (infrastructure): '
                                 + tail)
            health_path = train_out / 'health-rejection.json'
            data_rejection = train_out / 'data-rejection.json'
            if data_rejection.exists():
                raise EffectiveDataRejected(recipe, read_json(data_rejection))
            if health_path.exists():
                from controller.assistance_protocol import TrainingHealthRejected
                health = read_json(health_path)
                if health.get('failure_code') not in ('nonfinite_loss', 'nonfinite_gradient',
                        'adapter_not_updated', 'validation_regression'):
                    raise InfraError('Unknown training health failure')
                raise TrainingHealthRejected(recipe, health)
            raise InspectionRequired('Training ended without a structured health verdict: ' + tail)
        verified_training_result(train_out, adapter_dir)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(digest(request) + '\n')
    else:
        # Preserve the original launch/time receipt; cache reuse is a separate
        # event and must not erase incurred cost or failure attribution.
        write_json(output / 'train-reuse.json',
                   {'resumed': True, 'marker': digest(request), 'process_launches': 0})
        process_path = output / 'train-process.json'
        previous_process = read_json(process_path) if process_path.exists() else {}
        write_json(process_path, {**previous_process, 'resumed': True, 'marker': digest(request)})
        gpu = None
    if file_sha256(pool_path) != pool_sha:
        raise InspectionRequired('Training pool changed during training')
    result = verified_training_result(train_out, adapter_dir)
    verify_initialization(initialization)
    if result.get('initialization') != initialization:
        raise InspectionRequired('Training result initialization does not match the sealed request')

    # 修改A3: the service must be alive before we hot-load; connection-level
    # failures here are infrastructure, never candidate quality.
    try:
        model_client.ensure_served(BASE_MODEL_NAME)
        model_client.hot_load_lora(adapter_name, adapter_dir)
    except (model_client.ServiceIdentityError, httpx.HTTPError, OSError) as exc:
        raise InfraError(f'model service failure around hot-load: {exc!r}') from exc
    _verify_adapter(adapter_name)
    candidate = {**state, 'model': adapter_name, 'recipe': recipe,
                 'adapter_path': str(adapter_dir),
                 'data_version': state.get('data_version', 0)}
    summary = {'adapter': adapter_name, 'adapter_path': str(adapter_dir),
               'adapter_sha256': result.get('adapter', {}).get('sha256'),
               'recipe': recipe, 'derivation': derivation, 'initialization': initialization,
               'health': result['health'],
               'train_samples': result['train_samples'], 'pool_sha256': pool_sha,
               'train_seconds': result['seconds'], 'val_samples': result.get('val_samples'),
               'dropped': result.get('dropped'), 'gpu': gpu,
               'sample_diagnostics': result.get('sample_diagnostics', 'missing'),
               'observed_metrics': result.get('observed_metrics', 'missing'),
               'training_request_sha256': digest(request),
               'training_result_sha256': file_sha256(train_out / 'result.json'),
               'train_steps': result.get('receipt', {}).get('optimizer_steps'),
               'process': read_json(output / 'train-process.json') if (output / 'train-process.json').exists() else None}
    write_json(output / 'summary.json', summary)
    return candidate, summary


def _verify_adapter(name):
    try:
        if name not in model_client.served_model_id():
            raise InfraError(f'adapter {name} not listed after hot-load')
        message, _, _ = model_client.chat(
            [{'role': 'user', 'content': 'Reply with the word: ready'}],
            model=name, temperature=0.0)
    except (model_client.ServiceIdentityError, httpx.HTTPError, OSError) as exc:
        raise InfraError(f'adapter verification service failure: {exc!r}') from exc
    if not (message.get('content') or '').strip():
        raise InfraError(f'adapter {name} produced empty verification reply; no quality verdict')


def unload_adapter(name, keep=None):
    """Unload from the serving instance; optionally archive the binaries.

    修改B4: `keep` is a directory (usually <run>/rejected-adapters) that
    receives a copy of the LoRA before the ephemeral /root tree vanishes.
    The currently-served candidate stays usable; the archive makes a later
    free re-battle of a near-miss possible without paying training again.
    """
    try:
        model_client.unload_lora(name)
    except Exception:
        pass
    if keep:
        source = adapter_root() / name
        try:
            if source.exists():
                target = Path(keep) / name
                target.mkdir(parents=True, exist_ok=True)
                for f in source.iterdir():
                    if f.is_file():
                        shutil.copy2(f, target / f.name)
        except OSError:
            pass  # archiving is best-effort; rejection itself already stands


def training_source_weights(config, recipe):
    weights = dict(config['training'].get('source_weights', {}))
    return weights
