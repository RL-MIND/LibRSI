"""Validate old native partial evidence against the immutable evaluation task ledger."""
from pathlib import Path

def bound(directory,row):
 from common import read_json,digest,file_sha256
 from infra import InspectionRequired
 directory=Path(directory).resolve();partial=read_json(directory/'partial-trajectory.json')
 if partial.get('task_sha256') is not None:return partial['task_sha256']==digest(row)
 for parent in directory.parents:
  ledger=parent/'evaluation-tasks.json'
  if not ledger.exists():continue
  document=read_json(ledger)
  for entry in document.get('tasks',{}).values():
   if (parent/entry['outcome']).resolve()!=directory/'outcome.json':continue
   if entry['row_sha256']!=digest(row):return False
   evidence=entry['evidence_sha256'];required=[directory/n for n in ('outcome.json','partial-trajectory.json','episode-interface.json')]
   for p in required:
    key=str(p.relative_to(parent))
    if evidence.get(key)!=file_sha256(p):raise InspectionRequired('Bound partial evidence changed: '+str(p))
   interface=read_json(directory/'episode-interface.json');messages=partial.get('failed_request')
   if (interface['task_id']!=row['task_id'] or not messages or messages[0]!=interface['system_message'] or digest(messages[0])!=interface['system_message_sha256']):return False
   return True
  return False
 return False
