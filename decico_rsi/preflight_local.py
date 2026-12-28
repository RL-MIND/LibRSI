"""Offline local deployment validation and reproducibility receipt."""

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
    _validate_cli_outputs('--output')

import argparse
from benchmarks.bfcl_preflight import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='Prepared campaign config.json')
    parser.add_argument('--output', required=True, help='Project-local validation receipt')
    args = parser.parse_args()
    print(check(args.config, args.output))


if __name__ == '__main__':
    main()
