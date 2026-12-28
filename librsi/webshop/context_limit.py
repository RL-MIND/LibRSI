"""Preserve the original context budget and log deterministic budget rejection."""
import hashlib
import json
from pathlib import Path
import re
import time

def budgeted(call):
    def complete(*args, **kwargs):
        before=time.monotonic()
        try:
            return call(*args, **kwargs)
        except Exception as exc:
            path=Path(kwargs['directory'])
            path.mkdir(parents=True,exist_ok=True)
            response=getattr(exc,'response',None)
            payload={}
            if response is not None:
                try: payload=response.json()
                except ValueError: pass
            record={'wall_seconds':time.monotonic()-before,'exception':repr(exc),
                    'response':payload,
                    'status_code':None if response is None else response.status_code}
            error=payload.get('error',{})
            observed=re.search(r'passed (\d+) input tokens and requested (\d+) output tokens',error.get('message',''))
            limit=re.search(r"context length is only (\d+) tokens", error.get('message',''))
            if (record['status_code']==400 and error.get('param')=='input_tokens'
                    and observed and limit):
                prompt, requested=map(int,observed.groups())
                limit_tokens=int(limit[1])
                if limit_tokens==131072 and requested==256 and prompt+requested>limit_tokens:
                    record.update(cause='context_window_exhausted',rejected_prompt_tokens=prompt,
                                  requested_output_tokens=requested,max_context_tokens=limit_tokens)
                    (path/'http-failure.json').write_text(json.dumps(record,indent=2))
                    return {'content':None},{'finish_reason':'context_limit','prompt_tokens':None,
                         'completion_tokens':0,**record},hashlib.sha256((path/'request.json').read_bytes()).hexdigest()
            (path/'http-failure.json').write_text(json.dumps(record,indent=2))
            raise
    return complete
