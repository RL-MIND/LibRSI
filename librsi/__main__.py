"""Run from a LibRSI source checkout: python -m librsi --help."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'webshop':
        from .webshop.__main__ import main as webshop_main
        return webshop_main(argv[1:])
    if argv and argv[0] == 'alfworld':
        from .alfworld.__main__ import main as alfworld_main
        return alfworld_main(argv[1:])
    parser = argparse.ArgumentParser(description='LibRSI: configurable multi-operator RSI')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('webshop', help='WebShop prepare/smoke/evaluate/optimize/learn/dynmeanbo/spin/replay')
    commands.add_parser('alfworld', help='ALFWorld prepare/migrate-partition/evaluate/optimize/dynmeanbo/spin/learn/replay')
    validate = commands.add_parser('validate', help='Validate composition without model calls')
    validate.add_argument('--config', default=str(ROOT / 'configs/decico.yaml'))
    prepare = commands.add_parser('prepare', help='Seal configuration, plugins, data and evaluation code')
    prepare.add_argument('--config', default=str(ROOT / 'configs/decico.yaml'))
    prepare.add_argument('--output', required=True)
    for name in ('run', 'resume'):
        command = commands.add_parser(name, help='Execute an existing prepared campaign on Linux')
        command.add_argument('--campaign', required=True)
    report = commands.add_parser('report', help='Summarize real selection and gate evidence')
    report.add_argument('--campaign', required=True)
    args, extra = parser.parse_known_args(argv)
    if extra and args.command != 'prepare':
        parser.error('Unrecognized arguments: ' + ' '.join(extra))
    if args.command == 'validate':
        from .config import load
        from .registry import validate as check
        cfg = load(args.config)
        print(json.dumps({'status': 'valid_composition', 'iterations': cfg.get('iterations'),
                          'librsi': check(cfg), 'model_calls': 0}, indent=2))
        return 0
    if args.command == 'prepare':
        return subprocess.call([sys.executable, '-B', str(ROOT / 'prepare.py'),
                                '--config', str(Path(args.config).resolve()),
                                '--output', args.output, *extra])
    campaign = Path(args.campaign).resolve()
    if args.command == 'report':
        from .reporting import summarize
        print(json.dumps(summarize(campaign / 'run'), ensure_ascii=False, indent=2))
        return 0
    if sys.platform == 'win32':
        parser.error('Production runtime requires Linux; use the synchronized server checkout')
    if not (campaign / 'frozen-plan.json').is_file():
        parser.error('Prepare the campaign before running it')
    sys.path.insert(0, str(ROOT / 'decico_rsi'))
    from controller.resource_locks import inherited_fds
    from .deployment import assert_execution_allowed, shared_lease_fds
    assert_execution_allowed(ROOT)
    from .experiment_timing import ExperimentTimer, _successful
    with ExperimentTimer(campaign) as timer:
        code = subprocess.call([sys.executable, '-B', str(campaign / 'runtime/rsi_loop.py'),
                               '--config', str(campaign / 'config.json'),
                               '--output', str(campaign / 'run')], pass_fds=tuple(sorted(set(inherited_fds()) | set(shared_lease_fds()))))
        timer.success = _successful(code, campaign)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
