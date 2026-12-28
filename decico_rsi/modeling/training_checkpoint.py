"""Durable clean-update checkpoints. Explicit resume only; immutable generations."""
import hashlib,json,os,random
from pathlib import Path
import torch

VERSION = 'complete-training-checkpoint-v1'

def cpu_tree(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_tree(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu_tree(v) for v in x)
    return x

def save(root,model,optimizer,binding,progress,*,keep=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if any(p.grad is not None for p in model.parameters() if p.requires_grad):
        raise ValueError('Checkpoint requires clean accumulation boundary')
    step=progress['step'];dest=root/f'step-{step:06d}.pt'
    if dest.exists():raise ValueError('Checkpoint generation already exists')
    payload={'version':VERSION,'binding':binding,'progress':progress,
             'parameters':{n:cpu_tree(p) for n,p in model.named_parameters() if p.requires_grad},
             'buffers':{n:cpu_tree(b) for n,b in model.named_buffers()},
             'optimizer':cpu_tree(optimizer.state_dict()),'python_rng':random.getstate(),
             'torch_rng':torch.get_rng_state(),
             'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
    sha=hashlib.sha256(tmp.read_bytes()).hexdigest();tmp.replace(dest)
    receipt={'version':VERSION,'file':dest.name,'sha256':sha,'optimizer_steps':step,'binding':binding}
    q=dest.with_suffix('.json');q.write_text(json.dumps(receipt,sort_keys=True)+'\n')
    pointer=root/'latest.json';tmp=pointer.with_suffix('.tmp');tmp.write_text(json.dumps(receipt,sort_keys=True)+'\n');tmp.replace(pointer)
    if keep is not None:
        # Sync the new receipt and directory before reclaiming older generations.
        for path in (q, pointer):
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        if os.name != 'nt':
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        generations = sorted(root.glob('step-*.pt'), key=lambda path: int(path.stem.split('-')[1]))
        for stale in generations[:-keep]:
            stale.unlink()
            stale.with_suffix('.json').unlink(missing_ok=True)
    return receipt

def load(pointer,model,optimizer,binding):
    pointer=Path(pointer);r=json.loads(pointer.read_text())
    if r['binding']!=binding or r['version']!=VERSION:raise ValueError('Checkpoint binding mismatch')
    name=r['file']
    if Path(name).name!=name:raise ValueError('Checkpoint path escapes directory')
    p=pointer.parent/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Checkpoint bytes changed')
    state=torch.load(p,map_location='cpu',weights_only=False)
    if state['binding']!=binding or state['version']!=VERSION:raise ValueError('Checkpoint payload mismatch')
    params={n:p for n,p in model.named_parameters() if p.requires_grad};buffers=dict(model.named_buffers())
    if set(params)!=set(state['parameters']) or set(buffers)!=set(state['buffers']):raise ValueError('Checkpoint tensor set mismatch')
    with torch.no_grad():
        for group,stored in [(params,state['parameters']),(buffers,state['buffers'])]:
            for n,p in group.items():
                v=stored[n]
                if p.shape!=v.shape or p.dtype!=v.dtype:raise ValueError('Checkpoint tensor mismatch: '+n)
                p.copy_(v)
    optimizer.load_state_dict(state['optimizer']);optimizer.zero_grad(set_to_none=True)
    random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['progress']
