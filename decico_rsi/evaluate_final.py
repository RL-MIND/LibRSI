"""Evaluate the sealed mixed test split after a frozen or recursive campaign completes."""

# Establish output containment before importing third-party runtimes.
if __name__ == '__main__':
    import sys as _sys
    _sys.dont_write_bytecode = True
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from project_paths import initialize as _initialize_output_boundary
    _initialize_output_boundary()
    from modeling.student import bootstrap_cli as _bind_student
    _bind_student()
    from project_paths import validate_cli_outputs as _validate_cli_outputs
    _validate_cli_outputs('--campaign')

import sys
sys.dont_write_bytecode=True
import argparse
import json
from benchmarks.final import evaluate_final

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',required=True)
    args=parser.parse_args()
    report = evaluate_final(args.campaign)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    raise SystemExit(0 if report.get('status', 'complete') == 'complete' else 2)
