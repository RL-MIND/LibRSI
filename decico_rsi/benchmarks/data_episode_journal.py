"""Data-only durable episode commits; uncertain external calls never rerun here."""
from pathlib import Path
from common import digest, file_sha256, read_json, write_json, paired_episode_seed
from infra import InspectionRequired
VERSION='data-episode-commit-v1'

def binding(stage,request):
    stage=Path(stage)
    if set(request)!={'row','state','execution','solver'}:return None
    record=read_json(stage/'request.json')
    if record.get('sha256')!=digest(request) or record.get('request')!=request:
        raise InspectionRequired('Data episode stage inputs changed')
    episode=stage.parent/'episode'
    if read_json(stage.parent/'solver-receipt.json')!=request['solver']:
        raise InspectionRequired('Data episode solver receipt changed')
    return {'version':VERSION,'request_sha256':digest(request),'stage':str(stage.resolve()),
            'episode':str(episode.resolve())}

def begin(row,state,config,episode):
    episode=Path(episode);stage=episode.parent/'answer-stage'
    if not (stage/'request.json').is_file():return None
    request=read_json(stage/'request.json')['request'];bound=binding(stage,request)
    if not bound:return None
    if request['row']!=row or request['state']!=state or request['execution']!=config:
        raise InspectionRequired('Data episode execution differs from stage inputs')
    path=episode/'episode-commit.json'
    if path.exists():raise InspectionRequired('Data episode execution already dispatched; inspect its commit')
    write_json(path,{**bound,'status':'started'})
    return bound

def complete(bound,result):
    if bound is None:return
    episode=Path(bound['episode']);stage=Path(bound['stage'])
    files=[episode/n for n in ('static-generation.json','multi-turn-generation.json','partial-trajectory.json','simulation.json')]
    files.append(stage.parent/'solver-receipt.json')
    evidence={str(f.resolve()):file_sha256(f) for f in files if f.is_file()}
    write_json(episode/'episode-commit.json',{**bound,'status':'completed','result':result,
               'result_sha256':digest(result),'evidence':evidence})

def recover(stage,request):
    from modeling.generation_failure import policy
    if not policy() or set(request)!={'row','state','execution','solver'}:return False
    stage=Path(stage)
    if not (stage/'request.json').exists():return False
    episode=stage.parent/'episode';capsule=episode/'episode-commit.json'
    if not capsule.exists():return False
    bound=binding(stage,request);doc=read_json(capsule)
    if any(doc.get(k)!=v for k,v in bound.items()):raise InspectionRequired('Data episode commit identity changed')
    if doc.get('status')!='completed':return False
    result=doc['result'];row=request['row'];cfg=request['execution'];state=request['state']
    if (digest(result)!=doc['result_sha256'] or str(result.get('task_id'))!=str(row['task_id'])
        or result.get('domain')!=row['domain'] or result.get('seed')!=paired_episode_seed(row,cfg)
        or result.get('execution_model')!=state['model'] or type(result.get('resolved')) is not bool
        or Path(result.get('episode_dir','')).resolve()!=episode.resolve()):
        raise InspectionRequired('Data episode committed outcome binding changed')
    for name,sha in doc['evidence'].items():
        if file_sha256(name)!=sha:raise InspectionRequired('Data episode evidence changed')
    for f in (episode/'outcome.json',stage/'result.json'):
        if f.exists() and read_json(f)!=result:raise InspectionRequired('Data episode outcome differs from committed result')
    record=read_json(stage/'request.json')
    if (stage/'result.json').exists() and record.get('result_sha256')==file_sha256(stage/'result.json'):
        return False  # Let the normal journal reuse an already committed stage.
    write_json(episode/'outcome.json',result);write_json(stage/'result.json',result)
    write_json(stage/'request.json',{**record,'result_sha256':file_sha256(stage/'result.json')})
    write_json(stage/'recovered-commit.json',{'version':VERSION,'capsule_sha256':file_sha256(capsule),
        'request_sha256':digest(request),'model_calls_repeated':0})
    return True
