"""WebShop CLI, independent of BFCL campaign validation and GPU management."""
import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description='LibRSI WebShop text evaluation and Harness search')
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='Create immutable grouped partitions without model calls')
    prepare.add_argument('--data-root', required=True)
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--audit-size', type=int, default=500, help='Fixed category-balanced Audit task count; whole groups retained')
    prepare.add_argument('--seed', type=int, default=42)
    prepare.add_argument('--selection-per-type', type=int, default=30,
                         help='Held-out target/instruction groups per product category')
    prepare.add_argument('--env-python', default=sys.executable)
    for name in ('evaluate', 'smoke'):
        cmd = commands.add_parser(name, help='Evaluate a served Student' if name == 'evaluate' else 'Reset/step/replay without a model')
        cmd.add_argument('--partition', required=True)
        cmd.add_argument('--data-root', required=True)
        cmd.add_argument('--output', required=True)
        cmd.add_argument('--env-python', default=sys.executable)
        if name == 'evaluate':
            cmd.add_argument('--workers', type=int, default=8)
            cmd.add_argument('--api-base', required=True)
            cmd.add_argument('--model', required=True)
            cmd.add_argument('--role', choices=('improve', 'selection', 'audit', 'sealed_test'), default='improve')
            cmd.add_argument('--per-type', type=int)
            cmd.add_argument('--seeds', nargs='+', type=int, default=[42])
            cmd.add_argument('--max-steps', type=int, default=50)
            cmd.add_argument('--seconds', type=float, default=1200)
            cmd.add_argument('--request-timeout', type=float, default=120)
            cmd.add_argument('--temperature', type=float, default=0)
            cmd.add_argument('--available-actions', action='store_true')
            cmd.add_argument('--final', action='store_true', help='Explicit sealed-test access; never for tuning')
            cmd.add_argument('--harness', help='Frozen WebShop artifact.json from an accepted campaign state')
    optimize = commands.add_parser('optimize', help='Run GEPA, Meta Harness, ReasoningBank or ACE using Improve-only search')
    for name in ('config', 'partition', 'data-root', 'output'):
        optimize.add_argument('--' + name, required=True)
    optimize.add_argument('--api-base', help='Existing available inference endpoint; never started or switched here')
    optimize.add_argument('--model', help='Exact served Student model name; also used for proposals')
    optimize.add_argument('--env-python', default=sys.executable)
    optimize.add_argument('--check', action='store_true', help='Validate configuration and partitions without model calls')
    learn = commands.add_parser('learn', help='Re-ReST / ToolGrad / LLAMBO with isolated local LoRA training')
    for name in ('config', 'partition', 'data-root', 'output'):
        learn.add_argument('--' + name, required=True)
    learn.add_argument('--model', help='Supported base model identity, e.g. Qwen3.5-35B-A3B')
    learn.add_argument('--base-model', help='Local base weights directory')
    learn.add_argument('--gpu', help='Explicit idle GPU index or UUID; occupied devices are rejected')
    learn.add_argument('--python', default=sys.executable, help='Python with Transformers/PEFT for inference and training')
    learn.add_argument('--env-python', default=sys.executable, help='Independent WebShop CPU environment Python')
    learn.add_argument('--pool', help='Optional verified WebShop Student pool; no BFCL or Reflector data')
    learn.add_argument('--check', action='store_true', help='Offline configuration/data checks; no GPU/model calls')
    dm = commands.add_parser('dynmeanbo', help='Native WebShop Data/Model alternation, strict or componentwise V2')
    for name in ('config', 'partition', 'data-root', 'output'):
        dm.add_argument('--' + name, required=True)
    dm.add_argument('--python', default=sys.executable, help='Dedicated training Python')
    dm.add_argument('--env-python', default=sys.executable, help='WebShop CPU worker Python')
    dm.add_argument('--check', action='store_true', help='Offline config/data checks; no services or training')
    spin = commands.add_parser('spin', help='Fixed Improve demonstrations and raw Student self-play with the SPIN objective')
    for name in ('config', 'partition', 'data-root', 'output', 'pool'):
        spin.add_argument('--' + name, required=True)
    spin.add_argument('--python', help='Dedicated SPIN training Python; defaults to the bound training backend or current Python')
    spin.add_argument('--env-python', default=sys.executable, help='WebShop CPU worker Python')
    spin.add_argument('--check', action='store_true', help='Validate fixed demonstrations and config without model/GPU calls')
    replay = commands.add_parser('replay', help='Independently replay one recorded episode')
    replay.add_argument('--episode', required=True)
    replay.add_argument('--data-root', required=True)
    replay.add_argument('--env-python', default=sys.executable)
    args = vars(parser.parse_args(argv))
    command = args.pop('command')
    try:
        if command == 'prepare':
            from .tasks import build
            result = build(**args)
        elif command == 'evaluate':
            from .evaluation import evaluate
            result = evaluate(**args)
        elif command == 'replay':
            from .evaluation import replay
            result = replay(**args)
        elif command == 'optimize':
            from .campaign import optimize
            result = optimize(**args)
        elif command == 'dynmeanbo':
            from .dynmeanbo import run
            result = run(**args)
        elif command == 'spin':
            from .spin import run
            result = run(**args)
        elif command == 'learn':
            from .learning import learn
            result = learn(**args)
        else:
            from .evaluation import run_episode, replay
            from .tasks import load, subset
            from .io import write
            output = Path(args['output'])
            output.mkdir(parents=True, exist_ok=False)
            rows, manifest = load(args['partition'], 'improve')
            def look(messages, **kwargs):
                return {'role': 'assistant', 'content': 'search[shirt]'}, {'finish_reason': 'stop'}, 'scripted-search'
            results = []
            for row in subset(rows, 1):
                folder = output / row['task_id']
                item = run_episode(row, data_root=args['data_root'], output=folder,
                    completion=look, model='scripted-search-NOT-STUDENT', max_steps=2,
                    env_seed=manifest['seed'], env_python=args['env_python'])
                if not item['complete']:
                    raise RuntimeError(str(item['error']))
                proof = replay(folder, args['data_root'], env_python=args['env_python'])
                results.append({'task_id': row['task_id'], 'category': row['category'], **proof})
            result = {'complete': True, 'kind': 'environment_smoke_not_model_evaluation',
                      'model_calls': 0, 'games': len(results), 'results': results}
            write(output / 'smoke.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get('complete', True) else 2
    except (ValueError, RuntimeError, OSError) as exc:
        print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
