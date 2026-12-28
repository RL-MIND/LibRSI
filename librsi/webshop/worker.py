"""Native WebShop RPC; stdout contains only JSON, diagnostics go to stderr."""
from contextlib import redirect_stdout
import json
import sys
import traceback

from .env import NativeEnvironment


def main():
    env = NativeEnvironment()
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                operation = request.pop('op')
                with redirect_stdout(sys.stderr):
                    if operation == 'reset':
                        result = env.reset(**request)
                    elif operation == 'step':
                        result = env.step(request['action'])
                    elif operation == 'prepare':
                        result = env.prepare(**request)
                    else:
                        raise ValueError('Unknown environment operation')
                print(json.dumps(result, allow_nan=False), flush=True)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                print(json.dumps({'error': type(exc).__name__ + ': ' + str(exc)}), flush=True)
    finally:
        with redirect_stdout(sys.stderr):
            env.close()


if __name__ == '__main__':
    main()
