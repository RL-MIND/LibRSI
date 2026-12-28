"""Qwen3 dense entrypoint; same cancellation lifecycle, no hybrid-GDN patch."""
import sys,os,runpy,json
from pathlib import Path
sys.path[:0]=[str(Path(__file__).parent),str(Path(__file__).parent/'decico_rsi')]
def main():
 from modeling.architecture import validate_weights
 validate_weights(os.environ['DECICO_RSI_BASE_MODEL'],'Qwen3-4B')
 from controller.seed_service import identity
 os.environ['RSI_GDN_API_OWNER']=json.dumps(identity(os.getpid()))
 from modeling.request_lifecycle import install
 from vllm.v1.engine.async_llm import AsyncLLM
 install(AsyncLLM)
 sys.argv+=['--middleware','modeling.request_lifecycle.RequestLifecycle']
 runpy.run_module('vllm.entrypoints.openai.api_server',run_name='__main__')

if __name__=='__main__':main()
