"""Process cost records retain failed/unknown usage; interval union prevents double subtraction."""
from .data import atomic
from pathlib import Path
import json

def effective_seconds(first,end,interruptions):
    if end<first:raise ValueError('Invalid run interval')
    spans=[]
    for a,b in interruptions:
        if a is None or b is None: return None
        if b<a:raise ValueError('Negative interruption')
        a,b=max(a,first),min(b,end)
        if b>a:spans.append((a,b))
    merged=[]
    for a,b in sorted(spans):
        if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    return end-first-sum(b-a for a,b in merged)

def record_call(path,receipt):
    """Called in a transport's finally block, including context overflow/timeout.
    Unknown tokens must remain null; they are not zero-token calls.
    """
    required={'id','request_sha256','phase','started','ended','status','input_tokens','output_tokens','model_binding'}
    if not required<=set(receipt):raise ValueError('Incomplete call receipt')
    import fcntl
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_name(path.name+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        value=json.loads(path.read_text()) if path.exists() else {}
        old=value.get(receipt['id'])
        if old is not None and old!=receipt:raise ValueError('Call receipt changed')
        value[receipt['id']]=receipt;atomic(path,value)

def totals(receipts):
    return dict(model_calls=len(receipts),
        input_tokens_known=sum(r['input_tokens'] for r in receipts if r['input_tokens'] is not None),
        output_tokens_known=sum(r['output_tokens'] for r in receipts if r['output_tokens'] is not None),
        usage_complete=all(r['input_tokens'] is not None and r['output_tokens'] is not None for r in receipts),
        request_seconds=sum(r['ended']-r['started'] for r in receipts))
