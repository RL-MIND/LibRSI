"""Task-ID aligned native cache recovery; no completed task is re-executed."""
from pathlib import Path
from librsi.alfworld.io import read
from librsi.alfworld.round_audit_resume import verify_outcome

def prefix(directory,rows,binding,**kwargs):
 if read(directory/'binding.json')!=binding:raise ValueError('Evaluation binding changed')
 allowed={r['task_id']:r for r in rows};cached={}
 for p in directory.iterdir():
  if not p.is_dir():continue
  if p.name not in allowed:raise ValueError('Unexpected task directory')
  result=read(p/'outcome.json');verify_outcome(p,allowed[p.name],result,binding);cached[p.name]=result
 summary=directory/'summary.json'
 if summary.exists():
  previous=read(summary)['results']
  if {r['task_id']:r for r in previous}!=cached:raise ValueError('Summary/outcome cache mismatch')
 result=[]
 for row in rows:
  if row['task_id'] not in cached:break
  result.append(cached[row['task_id']])
 return result

def completed(directory,rows,binding):
 result={}
 for i,row in enumerate(rows):
  p=directory/row['task_id']
  if p.exists():
   value=read(p/'outcome.json');verify_outcome(p,row,value,binding);result[i]=value
 return result
