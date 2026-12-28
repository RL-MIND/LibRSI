"""Bounded observed facts for attribution; no task contract or hidden state."""
import json
from pathlib import Path
from common import read_json

KEYS = {"reservation_id", "user_id", "order_id", "status", "created_at", "cabin",
        "insurance", "flights", "passengers", "payment_history", "payment_methods",
        "total_baggages", "nonfree_baggages", "return_items", "return_payment_method_id"}

def context(episode_dir, max_chars=3000):
    try:
        messages = read_json(Path(episode_dir)/"simulation.json").get("messages") or []
    except (OSError, ValueError):
        return {"observations": [], "omitted": 0, "scope": "unavailable"}
    pending, observations = {}, []
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            for call in m.get("tool_calls") or []:
                pending[call.get("id")] = call
        elif m.get("role") == "user" and m.get("content"):
            observations.append({"message_index": i, "source": "user_statement_not_verified_fact", "text": m["content"]})
        elif m.get("role") == "tool" and m.get("error") not in (True, "true", "True"):
            call = pending.get(m.get("id"))
            if not call: continue
            try:
                value = m.get("content")
                value = json.loads(value) if isinstance(value, str) else value
            except (ValueError, TypeError): continue
            if isinstance(value, dict):
                facts = {k: v for k, v in value.items() if k in KEYS}
                if facts:
                    observations.append({"message_index": i, "source": "successful_tool_output",
                                         "tool": call.get("name"), "arguments": call.get("arguments"), "facts": facts})
    # Preserve first observations as well as later state changes. Never truncate
    # an individual fact into a misleading fragment; omission is explicit.
    targets = set()
    for m in messages:
        for call in m.get("tool_calls") or []:
            name = call.get("name", "")
            if name.startswith(("cancel_", "update_", "modify_", "return_", "exchange_")):
                args = call.get("arguments") or {}
                targets.update(str(args[k]) for k in ("reservation_id", "order_id") if k in args)
    def priority(obs):
        facts = obs.get("facts", {})
        if any(str(facts.get(k, "")) in targets for k in ("reservation_id", "order_id")):
            return 0 if obs.get("tool", "").startswith("get_") else 2
        if obs["source"] == "user_statement_not_verified_fact": return 1
        return 3
    observations.sort(key=priority)
    kept, used = [], 0
    for obs in observations:
        size = len(json.dumps(obs, ensure_ascii=False))
        if used + size <= max_chars:
            kept.append(obs); used += size
    return {"observations": sorted(kept, key=lambda o: o["message_index"]), "omitted": len(observations)-len(kept),
            "scope": "partial observed evidence; user statements are not independently verified; absence is unknown"}
