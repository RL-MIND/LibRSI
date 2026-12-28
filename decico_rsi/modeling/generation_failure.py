"""Sealed recovery of known, drained model failures; never mask infrastructure."""
import os
from pathlib import Path
from common import read_json,file_sha256,digest
from infra import InspectionRequired
VERSION='nonfatal-generation-v1'

def policy():
    path=os.environ.get('DECICO_RSI_GENERATION_FAILURE_AMENDMENT')
    if not path:return None
    from project_paths import output_path
    path=output_path(path);doc=read_json(path);plan=read_json(path.parent/'frozen-plan.json')
    if doc.get('version')!=VERSION or plan.get('generation_policy_sha256')!=file_sha256(path):
        raise InspectionRequired('Generation failure amendment changed')
    return doc

def terminal(exc):
    if not policy():return None
    from modeling import client
    if isinstance(exc,client.ContextTooLongError):
        reason=exc.details.get('reason')
        if reason not in ('repetition_repair_exhausted','generation_length','server_context_rejection'):return None
        attempts=exc.details.get('recovery_attempts',[])
        if reason=='repetition_repair_exhausted' and not attempts:return None
        for item in attempts:
            if item.get('version')=='long-generation-recovery-v1':
                proof=item.get('cancel_confirmation',{})
                if (proof.get('consecutive_idle_observations',0)<3 or proof.get('environment_action_executed') is not False):return None
        return {'kind':reason,'error_type':type(exc).__name__,'error':str(exc),'recovery_attempts':attempts,'environment_action_executed':False}
    if isinstance(exc,client.EpisodeTerminationError) and exc.kind in (
        'invalid_structured_output','tool_loop_exhausted','unconfirmed_tool_repeat','malformed_tool_recovery'):
        return {'kind':exc.kind,'error_type':type(exc).__name__,'error':str(exc),'details':exc.details,'environment_action_executed':False}
    if isinstance(exc,client.StructuredGenerationError):
        return {'kind':'invalid_structured_output','error_type':type(exc).__name__,'error':str(exc),'records':exc.records,'environment_action_executed':False}
    return None

def adopted_diagnosis(output,results):
    doc=policy()
    if not doc:return None
    items=list(doc.get('adopted_diagnoses',[]))
    if doc.get('adopted_diagnosis'):items.append(doc['adopted_diagnosis'])
    item=next((x for x in items if Path(x['output']).resolve()==Path(output).resolve()),None)
    if item is None:return None
    if digest(results)!=item['results_sha256']:raise InspectionRequired('Adopted diagnosis inputs changed')
    for filename,sha in item['evidence'].items():
        if file_sha256(filename)!=sha:raise InspectionRequired('Adopted diagnosis evidence changed')
    return item

def plugin_replay(directory,key,event):
    doc=policy()
    if not doc:return False
    items=list(doc.get('plugin_replays',[]))
    if doc.get('plugin_replay'):items.append(doc['plugin_replay'])
    item=next((x for x in items if Path(x['directory']).resolve()==Path(directory).resolve() and x['key']==key),None)
    if item is None:return False
    if digest(event)!=item['event_sha256']:raise InspectionRequired('Inspected plugin event changed')
    return True

def data_failure_result(exc,failure,row,state,config,directory):
    """Use the evaluator's sealed failure policy, not a Data-specific verdict."""
    from common import paired_episode_seed
    from evaluation.runner import _apply_execution_failure
    result={'task_id':str(row['task_id']),'domain':row['domain'],'detail':{},
        'seed':paired_episode_seed(row,config),'execution_model':state['model'],
        'execution_backend':config.get('_execution_backend','student'),
        'episode_dir':str(Path(directory)),'split_role':row.get('split_role'),'output_tokens':0}
    from modeling import client
    if isinstance(exc,client.StructuredGenerationError):
        exc=client.EpisodeTerminationError(str(exc),'invalid_structured_output')
    _apply_execution_failure(result,exc,config)
    result.update(generation_failure=failure,execution_status='completed_model_failure')
    result['detail']['generation_failure']=failure
    if config.get('_attempt') is not None:result['attempt']=config['_attempt']
    return result


def data_episode(invoke,row,state,config,directory):
    """Commit a real success/typed failure locally before returning to the stage."""
    from benchmarks.data_episode_journal import begin,complete
    from common import write_json
    bound=begin(row,state,config,directory) if policy() else None
    try:
        result=invoke(row,state,config,directory)
    except Exception as exc:
        failure=terminal(exc)
        if failure is None:raise
        result=data_failure_result(exc,failure,row,state,config,directory)
        complete(bound,result)  # Durable even if killed before outcome/stage writes.
        write_json(Path(directory)/'outcome.json',result)
        return result
    complete(bound,result)
    return result


def stage_replay(directory,request):
    """One inspected BFCL-local, unscored interruption may retry exact inputs."""
    doc=policy()
    if not doc:return False
    directory=Path(directory).resolve()
    item=next((x for x in doc.get('data_stage_replays',[]) if Path(x['directory']).resolve()==directory),None)
    if item is None:return False
    marker=directory/'inspected-replay-used.json'
    if marker.exists() or (directory.parent/'episode/outcome.json').exists():return False
    if (digest(request)!=item['request_sha256'] or file_sha256(directory/'request.json')!=item['request_file_sha256']):
        raise InspectionRequired('Inspected Data stage request changed')
    for name,sha in item['archived_evidence'].items():
        if file_sha256(name)!=sha:raise InspectionRequired('Interrupted Data evidence changed')
    from common import write_json
    write_json(marker,{'version':VERSION,'request_sha256':digest(request),'policy_sha256':file_sha256(os.environ['DECICO_RSI_GENERATION_FAILURE_AMENDMENT']),'old_episode_had_no_outcome':True,'retry_unit':'one interrupted local BFCL episode, exact request','completed_results_retried':False})
    return True
