"""Mutable, signed policy state for the decico_rsi operators and scheduler.

Implements the MetaRSI-v1 two-axis idea on top of the existing loop: each
operator's proposal policy (pi_i) and the scheduler policy (phi) are named,
digested, versioned objects the loop revises from feedback, bounded by a
contract (mutable vs protected). The decisive acceptance check (Eq.27 of the
paper) is that the *declared* modification equals the *actual* modification, so
every revision is a controlled edit to a named policy with a bounded audit
trail, never a free rewrite.

policy_state is RUN state: journaled and versioned within a run, and NOT part
of code_signature, so revising it does not open a new run. Protected surfaces
(the evaluator, McNemar alpha and decision rule, sandbox import whitelist,
artifact schemas, the evidence chain) are deliberately held OUTSIDE this
object: a revision cannot reach them, only the mutable candidate fields listed
below.
"""
import copy

from common import canonical, digest, read_json, write_json

# The recipe dimensions are an invariant of the model operator's identity;
# their VALUES (the grid) are mutable, the dimension names are not.
RECIPE_DIMS = ('learning_rate', 'effective_batch_size', 'epochs', 'data_mixture')

# Per-target permitted fields for a vertical (operator) or meta (scheduler)
# revision. Anything not listed is protected and unreachable from a revision.
MUTABLE = {
    'model': ['derive_system', 'recipe_space', 'failure_priorities_top',
              'fallback_ladder', 'one_dim_only'],
    'harness': ['derive_system', 'propose_system', 'suboperators',
                'fallback_map', 'reject_threshold', 'near_duplicate'],
    'data': ['script_system', 'n_tasks', 'max_repair_rounds',
             'sandbox_timeout_s', 'near_dup_threshold', 'per_target_cap',
             'synthesis_domains', 'contrast_test', 'failure_targets_top',
             'per_round_target', 'max_generation_attempts'],
    'scheduler': ['mix_llm', 'bandit_bonus', 'bandit_softmax_temp',
                  'bandit_uniform_floor', 'cost_weight', 'qualification',
                  'gate_confirm_reruns', 'gate_fresh_baseline', 'infra_retries',
                  'improve_tasks'],
}

# stop-condition spec per numeric/structured field; the revision may not land a
# value outside this envelope. str/list/dict fields are only token-guarded.
BOUNDS = {
    'model': {
        'failure_priorities_top': (1, 6), 'one_dim_only': bool,
        'fallback_ladder': list, 'recipe_space': dict, 'derive_system': str,
    },
    'harness': {
        'reject_threshold': (1, 6), 'near_duplicate': bool,
        'suboperators': list, 'fallback_map': dict,
        'derive_system': str, 'propose_system': str,
    },
    'data': {
        'n_tasks': (1, 40), 'max_repair_rounds': (1, 6),
        'sandbox_timeout_s': (10, 600), 'near_dup_threshold': (0.0, 1.0),
        'per_target_cap': (1, 40), 'synthesis_domains': list,
        'contrast_test': bool, 'failure_targets_top': (1, 6),
        'per_round_target': (4, 200),
        'max_generation_attempts': (1, 15), 'script_system': str,
    },
    'scheduler': {
        'mix_llm': (0.0, 1.0), 'bandit_bonus': (0.0, 1.0),
        'bandit_softmax_temp': (0.02, 2.0), 'bandit_uniform_floor': (0.0, 1.0),
        'cost_weight': (0.0, 0.1), 'gate_confirm_reruns': (0, 6),
        'gate_fresh_baseline': bool, 'infra_retries': (0, 5),
        'improve_tasks': (1, 60), 'qualification': dict,
    },
}

# Hard floors for qualification thresholds: a weakened gate is the canonical
# degenerate self-improvement failure, so the revisions may tune these but not
# below the floor that keeps the gate meaningful.
QUAL_FLOOR = {'min_samples': 100, 'min_tasks': 10, 'min_domains': 2,
              'min_failure_types': 2}

# Prompts must not encode task ids, answers, or named partition files: the same
# leak / language guards the operators already enforce on their outputs. A
# revision cannot relax these by editing the prompt text.
FORBIDDEN_PROMPT_TOKENS = ('###STOP###', 'evaluation_criteria', 'reward_basis',
                           'sealed_test', 'audit.jsonl', 'selection.jsonl',
                           'task_id')


class RevisionError(ValueError):
    """An operator/scheduler policy revision failed the Eq.27 contract."""


def identity(doc):
    return digest({k: v for k, v in doc.items() if k != 'version'})


def _key(entry):
    return (entry['field'], canonical(entry.get('old')), canonical(entry.get('new')))


def _actual_diff(old, new):
    out = []
    for f in sorted(set(old) | set(new)):
        if old.get(f) != new.get(f):
            out.append({'field': f, 'old': old.get(f), 'new': new.get(f)})
    return out


def _check_bounds(target, field, new):
    spec = BOUNDS.get(target, {}).get(field)
    if spec is None:
        return
    if spec is bool and not isinstance(new, bool):
        raise RevisionError(f'{target}.{field} must be a bool')
    if spec is str and not isinstance(new, str):
        raise RevisionError(f'{target}.{field} must be a string')
    if spec is list and not isinstance(new, list):
        raise RevisionError(f'{target}.{field} must be a list')
    if spec is dict and not isinstance(new, dict):
        raise RevisionError(f'{target}.{field} must be a dict')
    if isinstance(spec, tuple):
        lo, hi = spec
        if not isinstance(new, (int, float)) or isinstance(new, bool) \
                or not (lo <= new <= hi):
            raise RevisionError(f'{target}.{field}={new!r} out of [{lo}, {hi}]')


def _check_recipe_space(new):
    if 'failure_weight' in new:
        from modeling.recipe_space import validate_space
        try:
            validate_space(new)
        except ValueError as exc:
            raise RevisionError(str(exc)) from exc
        return
    if set(new) != set(RECIPE_DIMS):
        raise RevisionError(f'recipe_space dimensions must be exactly '
                            f'{sorted(RECIPE_DIMS)} (protected identity)')
    for dim, vals in new.items():
        if not isinstance(vals, list) or not vals:
            raise RevisionError(f'recipe_space.{dim} must be a non-empty list')


def _check_qualification(q):
    if set(q) != set(QUAL_FLOOR):
        raise RevisionError(f'qualification keys must be exactly '
                            f'{sorted(QUAL_FLOOR)}')
    for k, floor in QUAL_FLOOR.items():
        v = q.get(k)
        if not isinstance(v, int) or isinstance(v, bool) or v < floor:
            raise RevisionError(f'qualification.{k}={v!r} below hard floor {floor}')


def _check_prompt(text):
    low = (text or '').lower()
    for tok in FORBIDDEN_PROMPT_TOKENS:
        if tok.lower() in low:
            raise RevisionError(f'prompt contains forbidden token {tok!r}; '
                                f'revision would relax a leak guard')


def validate_field(target, field, new):
    """stop condition for one fielded change — bounds + structural floor +
    prompt leak guard. Returns None; raises RevisionError to reject."""
    _check_bounds(target, field, new)
    if target == 'scheduler' and field == 'gate_confirm_reruns':
        if type(new) is not int or new % 2:
            raise RevisionError('gate_confirm_reruns must be an even integer for majority voting')
    if target == 'model' and field == 'recipe_space':
        _check_recipe_space(new)
    if target == 'scheduler' and field == 'qualification':
        _check_qualification(new)
    if field in ('derive_system', 'propose_system', 'script_system'):
        _check_prompt(new)
    if target == 'model' and field == 'fallback_ladder':
        if not set(new) <= set(RECIPE_DIMS) | {'max_steps', 'failure_weight', 'bfcl_weight'}:
            raise RevisionError('fallback_ladder may only order the protected '
                                'recipe dimensions')
    if target == 'harness' and field == 'suboperators':
        from operators import harness_rsi
        if set(new) != set(harness_rsi.SUBOPERATORS):
            raise RevisionError('suboperators set is a protected identity; '
                                'only reordering is admissible')


def apply_declared_mod(doc, target, declared_mod):
    """Eq.27 acceptance. Returns a NEW doc with the revision applied.

    declared_mod = [{'field': str, 'old': Any, 'new': Any}, ...].
    Raises RevisionError unless every check holds:
      identity     target is a known policy section;
      containment  every declared field is in MUTABLE[target] (protected stay
                   untouched);
      staleness    the current value equals the declared 'old' (no blind
                   overwrite of a state the proposer did not actually read);
      stop         each new value is within bounds / floors / prompt guards;
      equality     the actual diff of (old, applied) equals declared_mod
                   exactly — the decisive one: no silent drift, every change
                   explicit.
    """
    if target not in MUTABLE:
        raise RevisionError(f'unknown policy target {target!r}')
    if (not isinstance(declared_mod, list) or not declared_mod
            or not all(isinstance(m, dict) for m in declared_mod)):
        raise RevisionError('declared_mod must be a non-empty list of dicts')
    for m in declared_mod:
        if set(m) < {'field', 'old', 'new'}:
            raise RevisionError('each declared_mod entry needs field/old/new')
    fields = [m['field'] for m in declared_mod]
    for f in fields:
        if f not in MUTABLE[target]:
            raise RevisionError(f'{target}.{f} is not a mutable surface '
                                '(protected)')
    if len(set(fields)) != len(fields):
        raise RevisionError('declared_mod lists a field twice')
    for m in declared_mod:
        if doc[target].get(m['field']) != m['old']:
            raise RevisionError(
                f"{target}.{m['field']}: current value != declared old "
                '(the proposer did not read the live policy)')
        validate_field(target, m['field'], m['new'])
    new_doc = copy.deepcopy(doc)
    for m in declared_mod:
        new_doc[target][m['field']] = copy.deepcopy(m['new'])
    actual = _actual_diff(doc[target], new_doc[target])
    if set(_key(e) for e in actual) != set(_key(e) for e in declared_mod):
        raise RevisionError('actual diff != declared_mod (the install would '
                            'change more or other than was declared)')
    new_doc['version'] = int(doc.get('version', 0)) + 1
    return new_doc


class PolicyState:
    """Thin wrapper over the policy doc dict for ergonomics + IO."""
    def __init__(self, doc):
        self.doc = doc

    @property
    def version(self):
        return int(self.doc.get('version', 0))

    @property
    def digest(self):
        return identity(self.doc)

    def get(self, target):
        return self.doc[target]

    def revise(self, target, declared_mod):
        return PolicyState(apply_declared_mod(self.doc, target, declared_mod))

    def write(self, path):
        write_json(path, self.doc)

    @classmethod
    def load(cls, path):
        return cls(read_json(path))

    @classmethod
    def seed(cls, config):
        from policy.defaults import seed as _seed
        return cls(_seed(config))
