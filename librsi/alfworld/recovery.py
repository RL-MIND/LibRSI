"""Explicit baseline inheritance; never resume an ambiguous model request."""
import copy
from pathlib import Path
from .io import read,digest

def comparable(config):
 value=copy.deepcopy(config)
 value.get('parallel_evaluation',{}).pop('proposal_request_timeout',None)
 value.get('parallel_evaluation',{}).pop('proposal_format',None)
 return value

def validated_baseline(source,binding,state,rows):
 source=Path(source).resolve();old=read(source/'run.json');status=read(source/'summary.json')
 if status.get('status')!='aborted':raise ValueError('Baseline recovery requires an explicitly aborted campaign')
 if comparable(old['config'])!=comparable(binding['config']):raise ValueError('Recovery changes experiment configuration')
 for k in ('model','api_base','env_seed','env_python','partition_sha256','rows_sha256','immutable_policy','gate'):
  if old[k]!=binding[k]:raise ValueError('Recovery binding mismatch: '+k)
 old_state=status['last_committed_state']
 if old_state['model']!=state['model'] or digest(read(Path(old_state['harness'])/'artifact.json'))!=digest(read(Path(state['harness'])/'artifact.json')):raise ValueError('Cannot inherit initial baseline after accepted updates')
 result={}
 for name,role in (('baseline-selection','selection'),('audit-initial','audit')):
  summary=read(source/name/'summary.json');bound=read(source/name/'binding.json')
  if bound['rows_sha256']!=digest(rows[role]) or bound['harness_sha256']!=Path(state['harness']).name:raise ValueError('Baseline identity mismatch')
  values=summary['results']
  if not summary['complete'] or len(values)!=len(rows[role]) or any(not r['complete'] for r in values):raise ValueError('Incomplete baseline cannot be inherited')
  if [r['task_id'] for r in values]!=[r['task_id'] for r in rows[role]]:raise ValueError('Baseline task order mismatch')
  summary['provenance']={'inherited_from':str(source/name),'regenerated':False}
  result[name]=summary
 return result
