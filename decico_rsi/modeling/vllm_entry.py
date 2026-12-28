"""Project service entry; the worker extension applies the actual GDN choice."""
import json
import os
import runpy
import sys


def main():
    from controller.seed_service import identity
    from modeling.gdn_adapter import environment_versions
    from modeling.architecture import validate_weights
    environment_versions()
    validate_weights(os.environ['RSI_GDN_MODEL_PATH'], os.environ['RSI_GDN_MODEL_NAME'])
    os.environ['RSI_GDN_API_OWNER'] = json.dumps(identity(os.getpid()))
    expected = 'modeling.gdn_worker.WorkerExtension'
    args = sys.argv[1:]
    if (args.count('--worker-extension-cls') != 1
            or args[args.index('--worker-extension-cls') + 1] != expected):
        raise ValueError('Required RSI GDN worker extension is missing or overridden')
    from modeling.request_lifecycle import install
    from vllm.v1.engine.async_llm import AsyncLLM
    install(AsyncLLM)
    sys.argv += ['--middleware', 'modeling.request_lifecycle.RequestLifecycle']
    runpy.run_module('vllm.entrypoints.openai.api_server', run_name='__main__')


if __name__ == '__main__': main()
