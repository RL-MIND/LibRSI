# Trace a round

[Quickstart](../README.md#quickstart) · [Demo source](../librsi/demo.py) · [Schedule code](../librsi/operator_v1/schedule.py)

The [demo](../librsi/demo.py) alternates two scripted callbacks. It runs the real schedule and decision code with one synthetic task per split. Its purpose is to show which artifacts belong to which decision.

```bash
python3 -m librsi.demo .runtime/trace
```

## Three ways to reach the next round

| Round | Proposal | Paired comparison | Retained state |
| ---: | :--- | :--- | :--- |
| 0 | Initial agent | No comparison | m0, h0, d0 |
| 1 | Model m1 and pool d1 | One win and no losses | m1, h0, d1 |
| 2 | Harness h2 | Both agents succeed, so the result is a tie | m1, h0, d1 |
| 3 | No nomination | Validation skipped | m1, h0, d1 |

In round 2, the operator produces a candidate. The runner sees no net improvement and retains the same agent. In round 3, the runner has no candidate to compare. Both rounds end with the same state, but their Validation costs differ.

```bash
cat .runtime/trace/round-2/validation-parent.json
cat .runtime/trace/round-2/validation-candidate.json
cat .runtime/trace/round-2/decision.json
cat .runtime/trace/round-3/decision.json
```

The demo uses `selection` for Validation. A null value signals that no comparison took place. Use `nominated` and `accepted` to classify the outcome and compare `parent` and `retained` to check inheritance.

## Check the trajectory

```bash
python3 - <<'PY'
import json
from pathlib import Path

root = Path(".runtime/trace")
for t in range(1, 7):
    row = json.loads((root / f"round-{t}/decision.json").read_text())
    print(t, row["method"], row["nominated"], row["accepted"])
    expected = row["candidate"] if row["accepted"] else row["parent"]
    assert row["retained"] == expected
assert len(list(root.glob("round-*/test.json"))) == 7
PY
```

Only the first nomination is accepted. The native benchmark runners use different on-disk names. Check the [runner guide](native.md) before reading a real run directory.
