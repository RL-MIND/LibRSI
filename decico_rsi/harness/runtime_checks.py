"""Bounded runtime checks using visible tools/messages only; no evaluation labels."""
import json
from benchmarks.scoring import value_valid, response_calls

class HarnessValidationRejected(ValueError):
    """A completed bounded guard rejection is behavior evidence, not an outage."""
    def __init__(self, problems, output_tokens=0):
        self.problems = problems
        self.output_tokens = output_tokens
        super().__init__('harness_runtime_validation_failed: ' + '; '.join(problems))


VERIFICATION_KEYS = {'before_done','schema_check','evidence_memory','require_observed_success','max_repairs','tool_dependencies'}


def validate_settings(value):
    if not isinstance(value,dict) or 'before_done' not in value or set(value)-VERIFICATION_KEYS:
        raise ValueError('Unknown verification fields')
    for key in set(value)-{'max_repairs','tool_dependencies'}:
        if type(value[key]) is not bool: raise ValueError('Verification switches must be boolean')
    if 'max_repairs' in value and (type(value['max_repairs']) is not int or not 0 <= value['max_repairs'] <= 2):
        raise ValueError('At most two corrective calls per turn')
    dependencies=value.get('tool_dependencies',[])
    if not isinstance(dependencies,list) or len(dependencies)>6 or any(
        not isinstance(d,dict) or set(d)!={'tool','requires_prior_return'} or
        any(not isinstance(v,str) or not v for v in d.values()) or d['tool']==d['requires_prior_return'] for d in dependencies):
        raise ValueError('tool_dependencies must contain at most six distinct-tool prerequisite rules')
    return value


def observed_state(messages):
    pending, results = {}, []
    for raw in messages:
        m = raw.model_dump(mode='json') if hasattr(raw,'model_dump') else raw
        if m.get('role') == 'assistant':
            for c in m.get('tool_calls') or []:
                pending[c.get('id')] = c.get('function',c).get('name','unknown')
        if m.get('role') == 'tool':
            call_id = m.get('tool_call_id',m.get('id'))
            if call_id in pending:
                results.append({'tool':pending.pop(call_id),'status':'error' if m.get('error') in (True,'true','True') else 'returned',
                                'observation':str(m.get('content',''))[:300]})
    return {'completed_calls':results[-12:], 'pending_calls':list(pending.values())}


def attach_evidence(messages, raw_messages):
    state = observed_state(raw_messages)
    return [*messages, {'role':'system','content':'Observed tool evidence (returned does not mean task completed): '+json.dumps(state,ensure_ascii=False)}]


def issues(response, tools, settings, messages=(), static=False):
    result=[]
    if settings.get('schema_check') or settings.get('tool_dependencies'):
        try:
            if static: calls=response_calls(response)
            else:
                calls=[]
                for c in response.get('tool_calls') or []:
                    f=c.get('function',c);args=f.get('arguments')
                    if isinstance(args,str):args=json.loads(args)
                    calls.append({'name':f.get('name'),'arguments':args})
            specs={t['function']['name']:t['function']['parameters'] for t in tools}
            returned={r['tool'] for r in observed_state(messages)['completed_calls'] if r['status']=='returned'}
            for call in calls:
                for rule in settings.get('tool_dependencies',[]):
                    if call['name']==rule['tool'] and rule['requires_prior_return'] not in returned:
                        result.append('Required prior tool result missing: '+rule['requires_prior_return'])
                if call['name'] not in specs: result.append('Unknown tool: '+str(call['name']))
                elif not isinstance(call['arguments'],dict) or not value_valid(call['arguments'],specs[call['name']]):
                    result.append('Arguments violate declared schema: '+call['name'])
        except (ValueError,TypeError,KeyError,SyntaxError): result.append('Malformed tool-call response')
    if settings.get('require_observed_success') and not response.get('tool_calls') and not static:
        state=observed_state(messages)
        # A returned response alone is never interpreted as business success.
        if state['pending_calls']: result.append('Unanswered tool calls remain; do not finish yet')
        text=(response.get('content') or '').lower()
        if state['completed_calls'] and state['completed_calls'][-1]['status']=='error' and any(
                word in text for word in ('successfully','completed','已完成','成功')):
            result.append('Latest observed tool failed; do not claim successful completion')
    return result


def correction(problems):
    return {'role':'system','content':'Runtime validation rejected the draft: '+ '; '.join(problems)+
            '. Produce a corrected response using only the observed evidence and tool schemas.'}
