"""Protocol enforcement at real task execution / real trainer entry boundaries."""
import json,os,time
from pathlib import Path
from .ledger import Receipts,UncertainReceipt
from .protocol import digest
from .data import atomic

class ImproveBudget:
    def __init__(self,path,scope):self.receipts=Receipts(path,scope,256)
    def execute(self,identity,request,invoke):
        # A completed logical execution is readable without spending new units.
        cached=self.receipts.cached(identity)
        if cached is not None:return cached
        self.receipts.reserve(identity,request)
        try:result=invoke()
        except BaseException:
            # Unknown transport outcome retains its reservation. Reconciliation
            # can release it only after proving no usable feedback was delivered.
            raise
        usable=type(result.get('resolved')) is bool and not result.get('error')
        self.receipts.settle(identity,result,usable=usable)
        return result

def training_entry(*,context,job_id,recipe,resume_receipt=None):
    """Invoke inside the actual trainer, never during LLM recipe proposals.
    A resumed job keeps its logical job ID. A from-scratch retry gets a new ID.
    """
    if context['kind'] not in ('hp','data_student','data_reflector'):raise ValueError('Unknown training role')
    ledger=Receipts(context['ledger'],context['scope'],6 if context['kind']=='hp' else 1)
    request=dict(recipe=recipe,parent_sha256=context['parent_sha256'],pool_sha256=context['pool_sha256'])
    marker=Path(context['directory'])/(job_id+'.training-start.json')
    if marker.exists() and resume_receipt is None:raise UncertainReceipt('Existing training start requires verified checkpoint resume or a new job ID')
    status=ledger.reserve(job_id,request)
    if status=='settled':
        if resume_receipt is None:raise UncertainReceipt('Do not rerun completed training under its old ID')
    # A reservation counts once even when a child later OOMs or fails health.
    marker=Path(context['directory'])/(job_id+'.training-start.json')
    if not marker.exists():atomic(marker,dict(id=job_id,request=request,pid=os.getpid(),started=time.time(),resume=resume_receipt))
    return ledger

def training_environment_entry(argv):
    raw=os.environ.get('LIBRSI_OPERATOR_V1_TRAIN_CONTEXT')
    if not raw:return
    context=json.loads(raw)
    args=list(argv)
    def val(flag):return args[args.index(flag)+1]
    recipe=dict(learning_rate=float(val('--lr')),effective_batch_size=int(val('--batch')),
                epochs=int(val('--epochs')),failure_weight=float(val('--failure-weight')))
    resume=val('--resume-checkpoint') if '--resume-checkpoint' in args else None
    training_entry(context=context,job_id=context['job_id'],recipe=recipe,resume_receipt=resume)

def metered_improve(service,state,directory,rows,invoke):
    from .protocol import enabled,METHODS
    cfg=getattr(service,'config',None) or service.context.config
    if not enabled(cfg):return invoke()
    method=cfg['method']
    if METHODS[method]!='harness':return invoke()
    c=service.context
    ledger=Receipts(Path(c.workdir)/'feedback.sqlite',f'{method}:{c.iteration}',256)
    identities=[digest([str(Path(directory).resolve()),str(r['task_id']),digest(state)]) for r in rows]
    requests=[dict(task_id=str(r['task_id']),state_sha256=digest(state),directory=str(directory)) for r in rows]
    ledger.reserve_many(list(zip(identities,requests)))
    # Native evaluation owns durable per-episode caches. The same directory is
    # replayed only through its binding checks, not by inventing a new receipt.
    summary=invoke()
    byid={str(r['task_id']):r for r in summary.get('results',[])}
    for identity,row in zip(identities,rows):
        result=byid.get(str(row['task_id']))
        if result is not None:
            usable=type(result.get('resolved')) is bool and not result.get('error')
            ledger.settle(identity,result,usable=usable)
    return summary

class OrderedTriples:
    """GEPA's pinned BatchSampler interface; input loader already has hash order."""
    def __init__(self):self.cursor=0;self.last_iteration=None
    def next_minibatch_ids(self,loader,state):
        ids=list(loader.all_ids())
        if self.cursor+3>len(ids):raise ValueError('No complete fresh triple remains')
        batch=ids[self.cursor:self.cursor+3];self.cursor+=3
        if len(set(batch))!=3:raise ValueError('GEPA requires three distinct tasks')
        return batch

def invoke_training(c,recipe,directory,invoke,kind='hp',new_ids=None):
    from .protocol import enabled
    if not enabled(c.config):return invoke()
    def filehash(path):
        import hashlib
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    context=dict(kind=kind,ledger=str(Path(c.workdir)/'training-receipts.sqlite'),
        scope=f'{kind}:{c.iteration}',directory=str(Path(c.workdir)/'training-starts'),
        parent_sha256=digest(c.state),pool_sha256=filehash(c.state.get('data_path')),
        job_id=digest(str(Path(directory).resolve()))[:24],new_ids=new_ids)
    previous=os.environ.get('LIBRSI_OPERATOR_V1_TRAIN_CONTEXT')
    os.environ['LIBRSI_OPERATOR_V1_TRAIN_CONTEXT']=json.dumps(context,sort_keys=True)
    try:return invoke()
    finally:
        if previous is None:os.environ.pop('LIBRSI_OPERATOR_V1_TRAIN_CONTEXT',None)
        else:os.environ['LIBRSI_OPERATOR_V1_TRAIN_CONTEXT']=previous

def verify_consumption(train_samples,output):
    raw=os.environ.get('LIBRSI_OPERATOR_V1_TRAIN_CONTEXT')
    if not raw:return
    context=json.loads(raw)
    retained=[s['sample_id'] for s in train_samples]
    expected=context.get('new_ids')
    if expected is not None:
        consumed=[i for i in retained if i in set(expected)]
        if len(expected)!=128 or len(set(expected))!=128 or len(consumed)!=128 or set(consumed)!=set(expected):
            raise ValueError('Exactly 128 NEW effective training IDs must survive actual encoding')
    atomic(Path(output)/'operator-v1-consumption.json',dict(job_id=context['job_id'],retained_train_ids=retained,
        new_train_ids=expected,new_count=len(expected) if expected is not None else None))
