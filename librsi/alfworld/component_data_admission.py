"""Protocol v2: independent verified-data admission; unchanged strict weight gates."""
from copy import deepcopy

def transition(parent,candidate,kind,*,data_proposal=None,model_pass=False):
 if kind not in ('data','model'):raise ValueError('Only alternating Data/Model stages')
 if candidate is not None and candidate['harness']!=parent['harness']:raise ValueError('Harness change forbidden')
 if kind=='model' and candidate is not None and candidate['data_path']!=parent.get('data_path'):raise ValueError('Model cannot replace accepted pool')
 state=deepcopy(parent);data_accepted=False
 if data_proposal is not None:
  if kind!='data' or not data_proposal.get('qualified') or not data_proposal.get('verified'):raise ValueError('Data requires native verification and unchanged qualification floors')
  if not data_proposal.get('data_path') or data_proposal['data_version']!=parent['data_version']+1:raise ValueError('Invalid pool commit')
  state.update(data_path=data_proposal['data_path'],data_version=data_proposal['data_version']);data_accepted=True
 if model_pass:
  if candidate is None:raise ValueError('No candidate to accept')
  if kind=='data' and (not data_accepted or candidate['data_path']!=state['data_path']):raise ValueError('Weights cannot refer to unadmitted data')
  state=deepcopy(candidate)
 return state,{'data_accepted':data_accepted,'model_accepted':bool(model_pass),'accepted':bool(model_pass),'state_updated':state!=parent}
