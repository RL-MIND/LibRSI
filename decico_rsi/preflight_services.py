"""Live forward checks for one sealed seed; uses no benchmark examples."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--student-api-base', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    os.environ['DECICO_RSI_API_BASE'] = args.student_api_base
    from modeling.student import bootstrap_cli
    bootstrap_cli(['--config', args.config])
    from project_paths import initialize, output_path
    initialize()
    from common import read_json
    from controller.frozen_campaign import verify
    from benchmarks.bfcl_profile import validate
    config = read_json(args.config)
    validate(config)
    verify(Path(args.config).resolve().parent, config)
    from modeling.service_probe import run
    from controller.call_meter import CallMeter, activate
    target = output_path(args.output, label='live service preflight report')
    # Keep operational calls separate from the campaign's performance ledger.
    with activate(CallMeter(target.with_suffix('.calls.json'), None)):
        report = run(config, target)
    print(json.dumps({'status': report['status'], 'report': str(target),
                      'benchmark_rows_read': 0, 'training_or_lora_tested': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
