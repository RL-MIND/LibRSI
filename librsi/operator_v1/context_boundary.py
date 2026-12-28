"""Recognize only a provider-confirmed hard context limit; never mask other HTTP errors."""
import json,re

def boundary(exc):
 import httpx
 if not isinstance(exc,httpx.HTTPStatusError) or exc.response.status_code!=400:return None
 try:body=exc.response.json()['error']
 except (ValueError,KeyError,TypeError):return None
 if body.get('param')!='input_tokens':return None
 text=body.get('message','');m=re.search(r'passed (\d+) input tokens and requested (\d+) output tokens.*context length is only (\d+)',text,re.S)
 if not m:return None
 inputs,outputs,cap=map(int,m.groups())
 if cap!=131072 or outputs not in (256,8192) or inputs+outputs<=cap:return None
 return dict(kind='context_window_exhausted',input_tokens_reported=inputs,requested_output_tokens=outputs,context_capacity=cap,provider_error=body,output_not_generated=True,usage_missing=True)

def commit(result,trace,proof,domain):
 executed=[s['environment'] for s in trace['steps'] if s.get('environment_executed')]
 last=executed[-1] if executed else trace['initial'];assert last['success'] is False
 reward=last.get('reward',0.)
 result.update(resolved=False,det_reward=float(reward),complete=True,usage_complete=False,error=None,termination='context_window_exhausted',failure_labels=[domain+':context_window_exhausted'],context_boundary=proof)
 return result
