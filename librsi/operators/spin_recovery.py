"""Import completed self-play samples and one proven cancelled original draw."""
from pathlib import Path
import copy

def import_generations(config,directory,contract):
    from common import read_json,write_json,digest,file_sha256
    source=config.get('_recovery_spin_journal');target=Path(directory)/'journal.json'
    if not source or target.exists():return
    from project_paths import PROJECT_ROOT
    source=Path(source).resolve()
    if not source.is_relative_to(PROJECT_ROOT):raise ValueError('SPIN journal outside project')
    old=read_json(source)
    if old['request']!=digest(contract):raise ValueError('SPIN opponent/sample contract changed')
    steps={}
    for k,v in old['steps'].items():
        if v['status']=='complete':
            if not k.startswith(('train/generate-','validation/generate-')):raise ValueError('Only pre-training generation can migrate')
            if v['result_sha256']!=digest(v['result']):raise ValueError('Historical sample changed')
            steps[k]=copy.deepcopy(v)
    imported=len(steps);recovered=[]
    calls_path=source.parents[3]/'calls.json'
    calls=read_json(calls_path)['calls'];calls=list(calls.values()) if isinstance(calls,dict) else calls
    from modeling.encoding import CHAT_TEMPLATE_KWARGS
    for key,entry in old['steps'].items():
        if entry['status']=='complete' or not key.startswith(('train/generate-','validation/generate-')):continue
        role,number=key.split('/generate-')
        request=read_json(source.parent/'generation'/role/number/'request.json')
        payload={k:v for k,v in request.items() if k!='backend'};payload['chat_template_kwargs']=dict(CHAT_TEMPLATE_KWARGS)
        sha=digest(payload)
        candidates=[c for c in calls if c['request_sha256']==sha and c.get('error_type')=='RepetitiveGeneration']
        if not candidates:raise ValueError('Uncertain generation has no confirmed original cancellation')
        event=min(candidates,key=lambda c:c['started_at']);path=Path(event['trace']['path']);proof=path.with_suffix('.cancel-confirmed.json')
        terminal=read_json(proof)
        if not terminal.get('request_terminal_evidence',{}).get('confirmed_terminal'):raise ValueError('Original request termination not proven')
        trace=read_json(path)
        if trace['request_sha256']!=sha or trace['status']!='repetition_cancelled':raise ValueError('Cancellation trace mismatch')
        message={'role':'assistant','content':''.join(trace.get('content_parts',[])),'_rsi_raw_prefix':True}
        if trace.get('tool_deltas'):message['tool_calls']=[v for k,v in sorted(trace['tool_deltas'].items(),key=lambda kv:int(kv[0]))]
        steps[key]={'request':entry['request'],'status':'complete','result':message,'result_sha256':digest(message)}
        recovered.append({'step':key,'trace':str(path),'trace_sha256':file_sha256(path),'proof_sha256':file_sha256(proof),'original_request_sha256':sha})
    write_json(target,{'request':old['request'],'steps':steps})
    write_json(Path(directory)/'generation-recovery-import.json',{'source':str(source),'source_sha256':file_sha256(source),'preserved_completed':imported,'recovered_raw_draws':recovered,'model_calls':0,'no_completed_sample_resampled':True})
