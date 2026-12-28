"""Vertical axis (MetaRSI-v1 L2): rewrite ONE operator's proposal policy from
how that operator has been performing, instead of running it. Produces a
policy delta (Delta pi), never a system delta — no selection gate applies.

The revision clears the Eq.27 contract in policy.state.apply_declared_mod:
identity of the target, containment in the mutable surface, staleness of the
declared `old`, stop-condition bounds, and the decisive check that the actual
diff equals the declared modification. A revision that touches a protected
surface or that drifts from its declaration is refused there.

Motivation: the base-loop operators already ask the model to *propose* changes
(prompt, surface, generator script) — the proposal policy was already half
explicit. This component makes the policy a named object and adds the agent
that rewrites it from feedback, so "how the operator proposes" is itself an
adjustable part of the RSI system rather than a frozen constant.
"""
import json

from common import write_json
from modeling import client as model_client
from policy import MUTABLE, PolicyState, RevisionError

SYSTEM = (
    'You are the vertical-revision component of an RSI loop (MetaRSI L2). You '
    'revise ONE operator\'s proposal policy from how that operator has been '
    'performing. You receive the target operator, its current MUTABLE policy '
    '(everything you may change, and the only fields you may change), its '
    'recent invocation ledger (what it proposed, what was accepted/rejected, '
    'what was discarded before it could run), and the failure diagnosis. '
    'Propose a CONTROLLED edit: a list of exact {field, old, new} changes on '
    'the target\'s mutable surface only. Reply with ONLY a JSON object: '
    '{"target": <the operator name, verbatim>, "declared_mod": [{"field": '
    'str, "old": <the current value, verbatim>, "new": <proposed value>}, ...], '
    '"rationale": str, "evidence_refs": [str, ...]}. Hard rules: change ONLY '
    'mutable fields; the declared `old` MUST equal the field\'s current value '
    'exactly; values must stay inside the contract (the installer rejects out-'
    'of-bounds or leak-guard-violating values); if the operator is performing '
    'well or you see no concrete waste to fix, return an empty declared_mod '
    'and explain in rationale. Prefer the smallest change that removes the '
    'largest recent waste.')


def revise(target, policy_state, feedback, model, output_dir=None):
    """Return (new PolicyState or None, record).

    None means the reviser chose to skip (empty declared_mod). RevisionError
    propagates if the model's proposal fails the Eq.27 install — the caller
    records it and keeps the live policy unchanged.
    """
    if target not in MUTABLE:
        raise RevisionError(f'unknown policy target {target!r}')
    from policy.state import apply_declared_mod
    current = {k: policy_state.get(target)[k] for k in MUTABLE[target]}
    payload = json.dumps(
        {'target': target, 'current_mutable_policy': current,
         'mutable_fields': list(MUTABLE[target]),
         'feedback': feedback}, ensure_ascii=False)
    value, records = model_client.structured(
        SYSTEM, payload,
        required=['target', 'declared_mod', 'rationale', 'evidence_refs'],
        model=model)
    if value.get('target') != target:
        raise RevisionError(
            f'identity: reviser returned target {value.get("target")!r}, '
            f'expected {target!r}')
    declared = value.get('declared_mod') or []
    if not declared:
        return None, {'target': target, 'skipped': True,
                       'rationale': value.get('rationale'),
                       'llm_records': len(records)}
    new_doc = apply_declared_mod(policy_state.doc, target, declared)
    new_state = PolicyState(new_doc)
    record = {'target': target, 'declared_mod': declared,
              'rationale': value.get('rationale'),
              'evidence_refs': value.get('evidence_refs'),
              'llm_records': len(records),
              'old_version': policy_state.version,
              'new_version': new_state.version,
              'old_digest': policy_state.digest,
              'new_digest': new_state.digest}
    if output_dir is not None:
        write_json(output_dir, record)
    return new_state, record
