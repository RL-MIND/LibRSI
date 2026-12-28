"""Explicit base-model initial data, NOT a fabricated accepted update."""
from pathlib import Path
from common import read_jsonl,write_jsonl,write_json,file_sha256
from learning.trajectories import validate_pool
def load(config, output, improve, state):
    spec=config['initial_data_pool']
    if state.get('adapter_path') or state['model']!=config['student']['name']:
        raise ValueError('Initial data requires the unchanged base Student')
    if set(spec)!=set(['path','sha256','protocol']):
        raise ValueError('Initial data requires a pinned protocol and content hash')
    if file_sha256(spec['path'])!=spec['sha256']:
        raise ValueError('Initial data pool changed')
    rows=read_jsonl(spec['path']);validate_pool(rows,improve)
    if not rows or len({s['sample_id'] for s in rows})!=len(rows):
        raise ValueError('Empty or duplicate initial data')
    dest=Path(output)/'initial-data/pool.jsonl';write_jsonl(dest,rows)
    result={**state,'data_path':str(dest.resolve()),'data_version':0}
    write_json(Path(output)/'initial-data/receipt.json',{'source':spec,'samples':len(rows),'model':state['model'],'adapter_path':None,'initialization_only':True,'accepted_update_claim':False})
    return {'state':result,'training_pool':str(dest.resolve()),'history':[],'recipe_history':[],'task_failures':{}}
