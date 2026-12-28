"""Fixed grouping and outcome semantics; neither costs nor held-out details."""
from benchmarks.bfcl_diagnostics import FAILURE_TYPES as BFCL_FAILURE_TYPES

FAILURE_TYPES = (
    "wrong_tool_selection", "malformed_arguments", "policy_violation",
    "missing_communication", "conversation_derailment", "premature_done",
    "unresolved_task",
) + BFCL_FAILURE_TYPES
CONTRACT_VERSION = "nested-rsi-0.3-beta-bernoulli-v1"
TREE_CONTRACT_VERSION = "fixed1-decision-tree-beta-bernoulli-v1"
OUTER_FEEDBACK_CONTRACT = "execution_evidence_before_outer_failure_v2"
MEASUREMENT_KINDS = ("local", "formal")


def success_contract(node):
    """Phase-one labels are local to each node; gain/state remain measurements."""
    if node == "outer.operator":
        return "formal_gate_accepted"
    family = node.split(".", 1)[0] if isinstance(node, str) else None
    contracts = {
        "data": "at_least_one_new_verified_deduplicated_training_trajectory",
        "harness": "legal_candidate_passed_local_validation",
        "model": "valid_recipe_healthy_training_and_passed_local_validation",
    }
    if family not in contracts or "." not in node:
        raise ValueError("Unknown decision-tree node: " + str(node))
    return contracts[family]


def primary_failure(counts):
    counts = counts or {}
    valid = {k: v for k, v in counts.items()
             if k in FAILURE_TYPES and type(v) is int and v > 0}
    return max(FAILURE_TYPES, key=lambda k: valid.get(k, 0)) if valid else "unknown"


def group(node, counts):
    if not isinstance(node, str) or not node:
        raise ValueError("A fixed decision node is required")
    return {"node": node, "primary_failure": primary_failure(counts)}


def _completed_attempt(nested):
    """A terminal author/validator verdict is evidence even without training.

    A selected decision or an empty trial list is not evidence of execution.
    The session stores a completed author's refusal/invalid reply in stop_info,
    whereas preflight resource/evaluation shortages have no such reply.
    """
    info = nested.get("stop_info") or {}
    if info.get("failure_kind") in {"proposal_invalid", "training_health_rejected", "needs_data"}:
        return True
    if any(isinstance(info.get(key), dict) and info[key] for key in ("proposal", "advice")):
        return True
    return any(trial.get("complete") is True and (
        trial.get("rejected") is True or
        isinstance(trial.get("local"), dict) and type(trial["local"].get("local_pass")) is bool)
        for trial in nested.get("trials", []))


def outer_success(record, *, evidence_aware=True):
    """Return None for unjudgeable execution, False for a completed no-op.

    The old cost-bandit ``reward_observed`` field is not the Bayesian label:
    bounded Data preparation and completed proposal rejection can legitimately
    yield no bandit reward while observing zero adopted formal improvement.
    ``evidence_aware=False`` preserves non-tree historical receipt semantics.
    """
    nested = record.get("nested") or {}
    stop = nested.get("stop_reason") or record.get("session_stop_reason")
    if stop in {"budget_exhausted", "dispatch_budget_exhausted"}:
        return None
    if record.get("status") in {"pending", "inconclusive", "interrupted"}:
        return None
    if type(record.get("accepted")) is not bool:
        return None
    if evidence_aware:
        if stop in {"insufficient_evidence", "insufficient_target_or_control_tasks"}:
            return None
        if stop in {"needs_data", "no_supported_recipe"} and not _completed_attempt(nested):
            return None
        if record.get("reward_observed") is False:
            # Explicitly preserve bounded Data's existing no-candidate contract.
            # Pauses never reach a committed data_not_ready history record.
            completed_data = record.get("reason") == "data_not_ready"
            gate = record.get("gate") or {}
            completed_gate = type(gate.get("accepted")) is bool
            completed_rejection = (record.get("quality_rejected") is True or
                                   record.get("reason") == "invalid_candidate" or
                                   _completed_attempt(nested))
            if not (completed_data or completed_gate or completed_rejection):
                return None
    return record["accepted"]
