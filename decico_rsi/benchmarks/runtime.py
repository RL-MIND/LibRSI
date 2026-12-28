"""Static function-call generation; inputs never contain expected answers."""
import json
import time
from pathlib import Path
from common import digest, paired_episode_seed, read_json, write_json
from benchmarks.scoring import response_calls, matches

STATIC_POLICY = ('Select the necessary tool calls. Reply only with a JSON array of objects '
                 'with keys name and arguments. Use [] when no tool applies. Do not execute tools.')


def prompt(row, extra=''):
    return [{'role':'system','content':
        STATIC_POLICY + ' Tool specifications:\n'+
        json.dumps(row['tools'],ensure_ascii=False,sort_keys=True)+'\n'+extra}]+row['messages']


def harness_extra(row, state):
    from harness.manager import for_domain
    artifact=read_json(Path(state['harness'])/'artifact.json')
    layer=for_domain(artifact,row['domain'])
    additions = [layer['instructions_extra']]
    # Keep the original static baseline unchanged. Only explicitly scoped
    # BFCL interventions add non-prompt advice with explicit static-task contracts.
    if row['domain'] in artifact.get('domain_overrides', {}):
        if layer['workflow_steps'] != artifact['workflow_steps']:
            additions.extend(layer['workflow_steps'])
        if layer['memory'] != artifact['memory']:
            additions.extend(layer['memory']['entries'])
        if layer['tool_notes'] != artifact['tool_notes']:
            additions.extend(f'Tool {name}: {note}' for name,note in layer['tool_notes'].items()
                if name in {t['function']['name'] for t in row['tools']})
        if layer['verification'] != artifact['verification'] and layer['verification']['before_done']:
            additions.append('Before replying, verify required arguments and tool-call consistency.')
    if row['domain'] == 'bfcl' and 'ace' in artifact:
        from harness.ace_context import render_context
        additions.append(render_context(artifact['ace']))
    if row['domain'] == 'bfcl' and 'reasoningbank' in artifact:
        from harness.reasoningbank_context import render_context as render_reasoningbank
        additions.append(render_reasoningbank(artifact['reasoningbank'], row))
    return '\n'.join(additions)


def run_episode(row,state,config,output, *, completion=None):
    from benchmarks.bfcl_multiturn import is_multiturn, run_episode as multi_episode
    if completion is not None and row.get('split_role') != 'improve':
        raise ValueError('Custom training completion is Improve-only')
    if is_multiturn(row):return multi_episode(row,state,config,output, completion=completion)
    from modeling import client
    from harness.manager import for_domain
    began=time.monotonic();output=Path(output)
    layer=for_domain(read_json(Path(state['harness'])/'artifact.json'),row['domain'])
    extra=harness_extra(row,state)
    messages=prompt(row,extra)
    from benchmarks.interface_evidence import static_context
    write_json(output/'episode-interface.json', {
        'schema_version': 1, 'task_id': row['task_id'],
        'domain_context': static_context(row['tools'], STATIC_POLICY),
        'system_message': messages[0],
        'system_message_sha256': digest(messages[0])})
    seed=paired_episode_seed(row,config)
    if config.get('_execution_backend')=='teacher':
        if row['split_role']!='improve':raise ValueError('Teacher cannot see held-out tasks')
        send=client.data_chat
    else:send=client.chat
    if completion is not None:send=completion
    from modeling.generation_recovery import CompletionUsage
    tokens = CompletionUsage()
    raw_send = send
    def send(messages, **kwargs):
        try:
            return raw_send(messages, **kwargs)
        except (client.ContextTooLongError, client.EpisodeTerminationError) as exc:
            write_json(output/'partial-trajectory.json', {
                **tokens.summary(), 'complete': False, 'failed_request': messages,
                'termination_details': exc.details})
            raise
    # Transport/context failures propagate to the common infrastructure handling.
    message,usage,request_sha=send(messages,model=state['model'],seed=seed,
        temperature=config.get('_temperature',config.get('eval_temperature',0)))
    from harness import runtime_checks
    verification = layer['verification']
    tokens.add(usage)
    checks = []
    max_repairs = 0 if config.get('_disable_static_repairs') else verification.get('max_repairs', 0)
    for repair in range(max_repairs + 1):
        problems = runtime_checks.issues(message, row['tools'], verification, static=True)
        if not problems: break
        checks.append({'issues':problems,'response':message,'usage':usage,'request_sha256':request_sha})
        if repair == max_repairs: break
        # Valid alternating dialogue; retain the actual rejected assistant draft.
        messages = messages + [{**message, 'role':'assistant'},
            {'role':'user','content':runtime_checks.correction(problems)['content']}]
        message,usage,request_sha=send(messages,model=state['model'],seed=seed,
            temperature=config.get('_temperature',config.get('eval_temperature',0)))
        tokens.add(usage)
    write_json(output/'runtime-checks.json',checks)
    try:
        prediction=response_calls(message);resolved=matches(row,prediction);parse_error=None
    except (ValueError,SyntaxError,TypeError,KeyError) as exc:
        prediction=[];resolved=False;parse_error=str(exc)
    labels=[] if resolved else ['malformed_arguments' if parse_error else 'unresolved_task']
    detail={'checker':row.get('bfcl_scoring', 'internal-strict-static-v1'),'parse_error':parse_error}
    # Reference-derived learning diagnostics never run on selection/audit/test.
    if config.get('bfcl_only') and row['domain']=='bfcl' and row.get('split_role')=='improve':
        from benchmarks.bfcl_diagnostics import diagnose
        diagnosis=diagnose(row,prediction,parse_error=parse_error)
        labels=diagnosis['labels']
        detail['bfcl_diagnosis']=diagnosis
    result={'task_id':row['task_id'],'domain':row['domain'],'benchmark':row['benchmark'],
        'resolved':resolved,'det_reward':float(resolved),'seed':seed,**tokens.summary(),
        'episode_dir':str(output),'failure_labels':labels, 'split_role':row.get('split_role'),
        'detail':detail,
        'seconds':time.monotonic()-began,'execution_model':state['model']}
    write_json(output/'static-generation.json',{'messages':messages,'response':message,'request_sha256':request_sha,
        'execution_backend':config.get('_execution_backend','student'), 'harness_extra':extra,
        'domain_context': {'policy': STATIC_POLICY,
            'tools': {t['function']['name']:t['function'].get('description','') for t in row['tools']},
            'tool_parameters': {t['function']['name']:t['function']['parameters'] for t in row['tools']}}})
    write_json(output/'outcome.json',result)
    return result
