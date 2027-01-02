"""Post-run diagnostics for a fixed panel of scored checkpoints."""

from .protocol import strict_pairs


def retention_history(rows, checkpoints):
    """Track baseline successes along an ordered sequence of checkpoints.

    The first checkpoint is the baseline. Inputs follow strict_pairs and must
    cover the same nonempty task panel at every checkpoint. A recovery means
    a previously lost baseline success is correct at the current checkpoint.
    A persistent loss has been wrong at every checkpoint since the baseline.

    Use only for retrospective reporting, never for nomination or selection.
    """
    rows = list(rows)
    checkpoints = iter(checkpoints)
    baseline = next(checkpoints, None)
    if not rows or baseline is None:
        raise ValueError("Expected a nonempty panel and a baseline")
    baseline = list(baseline)
    initial = strict_pairs(baseline, baseline, rows)
    persistent = set(initial["cells"]["right_right"])
    ever_lost = set()
    history = []
    for index, current in enumerate(checkpoints, start=1):
        paired = strict_pairs(baseline, list(current), rows)
        losses = set(paired["cells"]["right_wrong"])
        persistent.intersection_update(losses)
        ever_lost.update(losses)
        history.append({
            "checkpoint": index,
            "net_gain": paired["wins"] - paired["losses"],
            "gained": paired["cells"]["wrong_right"],
            "lost": paired["cells"]["right_wrong"],
            "persistent_loss": sorted(persistent),
            "recovered": sorted(ever_lost - losses),
        })
    return history
