"""Content identities for retained artifacts and raw request accounting."""
import hashlib
import json
from pathlib import Path
from .protocol import digest
from .accounting import totals
from .data import atomic

def content(name):
    if not name:
        return None
    path = Path(name)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        with path.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()
    files = {str(p.relative_to(path)):content(p) for p in sorted(path.rglob('*'))
             if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    if not files:
        raise ValueError(f'Empty artifact directory: {path}')
    return digest(files)

def identities(state,cfg):
    return dict(weight_index=cfg['weight_manifest_sha256'],
                adapter=content(state.get('adapter_path')),pool=content(state.get('data_path')),
                harness=content(state['harness']))

def reconcile(decision, proposal, state, cfg):
    if (decision['parent']!=state or decision['candidate']!=proposal['candidate']
            or decision['formal_state']!=(proposal['candidate'] if decision['accepted'] else state)
            or decision['formal_state_sha256']!=digest(decision['formal_state'])):
        raise ValueError('Decision does not match persisted proposal')
    if decision['retained_assets']!=identities(decision['formal_state'],cfg):
        raise ValueError('Retained artifact drift')

def summarize_run(cfg, out):
    """Run after a campaign. Never substitute zero for an unrecorded cost."""
    out=Path(out)
    requests={}
    for p in (Path(cfg['request_ledger'])/'requests').glob('*/receipt.json'):
        r=json.loads(p.read_text())
        i=(r.get('experiment_phase') or {}).get('iteration',-1)
        requests.setdefault(i,[]).append(r)
    stats=[]
    for i in range(-1,6):
        folder=out/f'round-{i:03}' if i>=0 else out/'audit-initial'
        if not folder.exists():
            continue
        rr=requests.get(i,[])
        done=[r for r in rr if r.get('ended') is not None]
        usage=totals(done) if done else None
        if usage and len(rr)!=len(done):
            usage['usage_complete']=False
        training=[json.loads(p.read_text()) for p in folder.rglob('training/result.json')]
        steps=[r.get('recipe',{}).get('actual_optimizer_steps') for r in training]
        stats.append(dict(round=i+1,usage=usage,incomplete_requests=len(rr)-len(done),
                      recorded_optimizer_steps=sum(steps) if steps and None not in steps else None))
    atomic(out/'usage-summary.json',stats)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=summarize_run.__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    summarize_run(json.loads(args.config.read_text()),args.output)
