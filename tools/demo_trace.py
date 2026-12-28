"""Display the decisions saved by librsi.demo, using only the standard library."""
import argparse
import json
from pathlib import Path


def show(root):
    schedule = json.loads((root / "run.json").read_text())["schedule"]
    print("Round  Method  Wins  Losses  Decision       State")
    for i in range(1, len(schedule) + 1):
        folder = root / f"round-{i}"
        row = json.loads((folder / "decision.json").read_text())
        state = json.loads((folder / "state.json").read_text())
        pair = row["selection"]
        if not row["nominated"]:
            wins = losses = "-"
            decision = "No nomination"
        else:
            wins, losses = pair["wins"], pair["losses"]
            if row["accepted"]:
                decision = "Accepted"
            else:
                decision = "Tie" if wins == losses else "Rejected"
        print(f"{i:<7}{row['method']:<8}{wins!s:<6}{losses!s:<8}{decision:<15}"
              f"{state['checkpoint']} {state['harness']} {state['pool']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Existing librsi.demo output")
    try:
        show(parser.parse_args().directory)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"Expected a complete librsi.demo trace. {error}")
