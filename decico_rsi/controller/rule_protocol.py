"""Fixed evidence protocol and explicit rule-revision modes for RSI-8."""
import copy
from policy.state import MUTABLE, apply_declared_mod

MODES = ('legacy', 'propose_only', 'frozen')
# These determine the strength of evidence, not how to search for improvements.
EVIDENCE_FIELDS = ('qualification', 'gate_confirm_reruns', 'gate_fresh_baseline')
SCHEDULER_V2_FIELDS = ('mix_llm', 'bandit_bonus', 'bandit_softmax_temp',
                       'bandit_uniform_floor', 'cost_weight')


def mode(config):
    value = config.get('rule_revision_mode', 'legacy')
    if value not in MODES:
        raise ValueError('Unknown rule_revision_mode')
    return value


def validate_candidate(base, candidate, config=None):
    """Reapply the declared mutable diff instead of trusting a supplied policy file."""
    if set(base) != set(candidate):
        raise ValueError('Policy sections changed')
    reconstructed = copy.deepcopy(base)
    from controller.assistance_protocol import scheduler_only
    restricted = scheduler_only(config or {})
    changed = False
    for target in MUTABLE:
        if set(base[target]) != set(candidate[target]):
            raise ValueError('Policy field set changed: ' + target)
        mods = [{'field': k, 'old': base[target][k], 'new': candidate[target][k]}
                for k in base[target] if base[target][k] != candidate[target][k]]
        if restricted and mods and (target != 'scheduler' or any(
                m['field'] not in SCHEDULER_V2_FIELDS for m in mods)):
            raise ValueError('V2 C rule candidates may change only the five scheduler fields')
        if target == 'scheduler' and any(m['field'] in EVIDENCE_FIELDS for m in mods):
            raise ValueError('A rule candidate cannot change evidence strength')
        if mods:
            reconstructed = apply_declared_mod(reconstructed, target, mods)
            changed = True
    if not changed:
        raise ValueError('Rule candidate makes no effective change')
    for key in base:
        if key not in MUTABLE and key != 'version' and candidate[key] != base[key]:
            raise ValueError('Protected policy metadata changed')
    if type(candidate.get('version')) is not int:
        raise ValueError('Policy version must be integer')
    # Normalize bookkeeping rather than letting arbitrary version numbers affect identity.
    return reconstructed
