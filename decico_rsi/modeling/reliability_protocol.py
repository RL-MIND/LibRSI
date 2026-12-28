"""Sealed opt-in reliability protocol; no labels, scores or model substitution."""
from copy import deepcopy
import json
import os

ENV='DECICO_RSI_SERVICE_RELIABILITY_V2'
VERSION='student-service-reliability-v2'


def bind(config):
    from modeling.structured_recovery import bind as bind_structured
    bind_structured(config)
    from modeling.reasoningbank_recovery_protocol import bind as bind_arrays
    bind_arrays(config)
    value=config.get('service_reliability')
    if value is None:
        os.environ.pop(ENV,None);return
    if (not isinstance(value,dict) or set(value)!={'version','student_inflight','generation_wall_seconds','strict_call_json'}
        or value['version']!=2 or type(value['version']) is not int or value['student_inflight']!=1
        or type(value['student_inflight']) is not int or value['strict_call_json'] is not True
        or type(value['generation_wall_seconds']) not in (int,float)
        or not 30<=value['generation_wall_seconds']<=600 or config.get('inference_mode')!='student_only'):
        raise ValueError('Invalid explicit Student service reliability protocol')
    os.environ[ENV]=json.dumps(value,sort_keys=True)


def current():
    raw=os.environ.get(ENV)
    return json.loads(raw) if raw else None


def call_schema(multiturn=False,repeat_confirmation=False):
    call={'type':'object','properties':{'name':{'type':'string'},'arguments':{'type':'object'}},
          'required':['name','arguments'],'additionalProperties':False}
    array={'type':'array','items':call}
    if not multiturn:return array
    options=[array,{'type':'string'}]
    if repeat_confirmation:
        options.append({'type':'object','properties':{'repeat_query_reason':{'type':'string','minLength':8,'maxLength':1000},
            'calls':{'type':'array','items':call,'minItems':1,'maxItems':1}},
            'required':['repeat_query_reason','calls'],'additionalProperties':False})
    return {'anyOf':options}


def prepare_payload(payload):
    if current() is None or payload.get('response_format') or payload.get('tools'):return payload
    messages=payload.get('messages') or []
    if not messages or messages[0].get('role')!='system':return payload
    system=messages[0].get('content')
    if not isinstance(system,str):return payload
    from benchmarks.runtime import STATIC_POLICY
    from benchmarks.bfcl_multiturn import POLICY
    static=system.startswith(STATIC_POLICY)
    multi=system.startswith(POLICY)
    if not (static or multi):return payload
    result=deepcopy(payload)
    result['response_format']={'type':'json_schema','json_schema':{'name':'bfcl_agent_step_v2',
        'strict':True,'schema':call_schema(multi,'<tool_loop_recovery>' in system)}}
    return result


def validate_response(payload,message):
    if current() is None:return
    output=payload.get('response_format',{})
    if output.get('type') not in ('json_schema','json_object'):return
    from infra import InspectionRequired
    from jsonschema import Draft202012Validator
    try:
        text=message.get('content')
        if not isinstance(text,str):raise ValueError('Missing structured content')
        value=json.loads(text,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
        if output['type']=='json_schema':Draft202012Validator(output['json_schema']['schema']).validate(value)
        elif not isinstance(value,dict):raise ValueError('Expected a JSON object')
    except Exception as exc:
        raise InspectionRequired('Structured Student service returned invalid format; inspect stream trace, no task verdict') from exc


def extra_repetition(text):
    from modeling.reasoningbank_recovery_protocol import detect_array_cycle
    signal=detect_array_cycle(text)
    if signal:return signal
    if current() is None or not isinstance(text,str) or len(text)<16384:return None
    # Short cycles in unstructured output (including repeated control tokens).
    # Exempt JSON, code and native tools; unfinished call arrays use separate proof.
    if text.lstrip().startswith(('[','{')) or '```' in text:return None
    tail=text[-16384:]
    for period in range(1,129):
        if tail[period:]==tail[:-period]:
            return {'version':VERSION,'kind':'short_unstructured_cycle','period_chars':period,
                    'verified_chars':len(tail),'minimum_complete_cycles':len(tail)//period,
                    'environment_action_executed':False}
    return None


def probe_observation(report, callback):
    """Record bounded agent failures; propagate genuine infrastructure errors."""
    from modeling import client
    from modeling.structured_recovery import ENV as structured_env
    try:
        return callback()
    except (client.EpisodeTerminationError, client.ContextTooLongError) as exc:
        if not os.environ.get(structured_env):
            raise
        report.setdefault('model_behavior_warnings', []).append({
            'kind': getattr(exc, 'kind', 'context_exhaustion'),
            'message': str(exc), 'not_a_service_identity_failure': True})
        return None


def probe_quality(report, callback):
    """Probe answer quality is diagnostic, not proof of service identity."""
    from jsonschema import ValidationError
    from modeling.structured_recovery import ENV as structured_env
    try:
        callback()
    except (ValueError, ValidationError) as exc:
        if not os.environ.get(structured_env):
            raise
        report.setdefault('model_behavior_warnings', []).append({
            'kind': 'operational_probe_answer_mismatch', 'message': str(exc),
            'not_a_service_identity_failure': True})


def check_complex_service(output):
    """Handwritten operational format/identity probes; never benchmark rows."""
    if current() is None:return None
    from common import write_json
    from modeling import client
    from benchmarks.runtime import prompt
    from benchmarks.scoring import response_calls
    from controller.call_meter import phase
    from pathlib import Path
    nested={'type':'object','properties':{'text':{'type':'string'},'metadata':{'type':'object',
        'properties':{'ids':{'type':'array','items':{'type':'integer'}}},'required':['ids']}},
        'required':['text','metadata']}
    tools=[{'type':'function','function':{'name':'health_echo_'+str(i),'description':'Echo a structured record.',
           'parameters':deepcopy(nested)}} for i in range(16)]
    # Long catalog, quoted/unicode strings, nested arrays, parallel and empty calls.
    cases=[('Use health_echo_7 with text equal to café and metadata ids [3, 7].',1),
           ('Use health_echo_2 with text equal to hello and metadata ids [1]. Also use health_echo_5 with text equal to world and metadata ids [2].',2),
           ('No tool call is requested. Return [].',0)]
    report={'version':VERSION,'input_source':'handwritten_nested_tool_catalog_v2','benchmark_rows_read':0,
            'used_for_learning_or_selection':False,'results':[],'status':'running'}
    try:
        for index,(request,count) in enumerate(cases):
            messages=prompt({'tools':tools,'messages':[{'role':'user','content':request}]})
            with phase('complex-service-preflight'):
                observation=probe_observation(report,lambda:client.chat(messages,seed=29001+index,temperature=0.))
            if observation is None:continue
            response,usage,sha=observation
            def check_answer():
                calls=response_calls(response)
                if len(calls)!=count:raise ValueError('Complex service probe incorrect call count')
                for call in calls:
                    if call['name'] not in {t['function']['name'] for t in tools}:raise ValueError('Probe invented a tool')
                    from jsonschema import Draft202012Validator
                    Draft202012Validator(nested).validate(call['arguments'])
            probe_quality(report,check_answer)
            report['results'].append({'index':index,'response':response,'usage':usage,'request_sha256':sha})
        from benchmarks.bfcl_multiturn import POLICY
        from benchmarks.tool_loop_recovery import GUIDANCE
        for index,extra in enumerate(('',GUIDANCE)):
            messages=[{'role':'system','content':POLICY+extra},
                      {'role':'user','content':'This is an operational format check with no available tools or requested action. Return [].'}]
            with phase('complex-service-preflight'):
                observation=probe_observation(report,lambda:client.chat(messages,seed=29101+index,temperature=0.))
            if observation is None:continue
            response,usage,sha=observation
            def check_empty():
                if json.loads(response['content'])!=[]:raise ValueError('Multi-turn schema probe did not return the empty action')
            probe_quality(report,check_empty)
            report['results'].append({'index':3+index,'response':response,'usage':usage,'request_sha256':sha})
        report['status']='passed'
        return report
    except Exception as exc:
        report.update(status='failed',error_type=type(exc).__name__,error=str(exc));raise
    finally:write_json(Path(output).with_name('complex-service-preflight.json'),report)
