"""Lossless learning-pool persistence and explicitly bound legacy recovery.

JSON object insertion order affects pinned simulator state initialization.
Keep it on disk. Restore legacy canonical JSONL only from hash-bound original
preparation evidence with an identical canonical sample at every position.
"""
from pathlib import Path
import json
from common import read_json,read_jsonl,file_sha256,digest,atomic_text,canonical
from infra import InspectionRequired
VERSION='learning-pool-order-v1'

def load(path):
    path=Path(path);stored=read_jsonl(path);witness=path.with_name(path.name+'.order-proof.json')
    if not witness.exists():return stored
    proof=read_json(witness)
    if proof.get('version')!=VERSION or proof.get('pool_sha256')!=file_sha256(path):
        raise InspectionRequired('Learning pool order witness mismatch')
    source=Path(proof['source_progress'])
    if file_sha256(source)!=proof['source_sha256']:raise InspectionRequired('Original pool order evidence changed')
    original=read_json(source)['samples'];lookup={s['sample_id']:s for s in original}
    if len(lookup)!=len(original):raise InspectionRequired('Duplicate original sample identity')
    restored=[]
    for sample in stored:
        other=lookup.get(sample['sample_id'])
        if other is None or canonical(other)!=canonical(sample):raise InspectionRequired('Pool order recovery changes sample content')
        restored.append(other)
    if proof.get('sample_ids_sha256')!=digest([s['sample_id'] for s in stored]):raise InspectionRequired('Pool order recovery changes membership/order')
    return restored

def save(path,samples):
    path=Path(path)
    if path.with_name(path.name+'.order-proof.json').exists():
        raise InspectionRequired('Do not overwrite a legacy pool bound to recovery evidence')
    atomic_text(path,''.join(json.dumps(s,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n' for s in samples))

def recover_preparation(root,contract,state,diagnosis,improve,pool_path,config,harness_policy):
    receipt=Path(root)/'completed-preparation-recovery.json'
    if not receipt.exists():return None
    proof=read_json(receipt)
    if proof.get('version')!=VERSION or proof.get('contract')!=contract:
        raise InspectionRequired('Completed preparation recovery contract changed')
    for relative,h in proof['evidence_sha256'].items():
        p=(Path(root)/relative).resolve()
        if not p.is_relative_to(Path(root).resolve()) or file_sha256(p)!=h:
            raise InspectionRequired('Completed preparation evidence changed')
    initial=load(pool_path) if pool_path else []
    progress=read_json(Path(root)/'progress.json')
    if progress['signature']!=digest([state,diagnosis,improve,initial,config,harness_policy]):
        raise InspectionRequired('Completed preparation inputs changed')
    summary=read_json(Path(root)/'summary.json');nested=read_json(Path(root)/'nested-summary.json')
    pool=Path(root)/'pool.jsonl'
    if (not summary['readiness']['ready'] or nested['status']!='candidate_ready'
        or nested['pool_sha256']!=file_sha256(pool) or nested['pool_size']!=summary['pool_size']):
        raise InspectionRequired('Completed preparation is not a bound ready candidate')
    # Strict original validators still reexecute every proof; no model calls.
    from benchmarks.bfcl_tasks import validate_sample
    allowed={('bfcl',str(r['task_id'])):r for r in improve}
    for sample in load(pool):validate_sample(sample,allowed)
    return {**state,'data_path':str(pool),'data_version':state.get('data_version',0)+1},{**summary,'nested':nested}
