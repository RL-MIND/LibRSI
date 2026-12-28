"""Opt-in exact JSON call-array cycle detection for a sealed run protocol.

This is a generation-recovery signal, never a benchmark verdict. Native tool
call deltas, completed arrays, ordinary data arrays, and short loops are exempt.
"""
import json
import os
VERSION='json-call-array-cycle-v1'
ENV='DECICO_RSI_JSON_CALL_ARRAY_RECOVERY'


def bind(config):
    setting=config.get('generation_recovery_protocol')
    if setting is None:
        os.environ.pop(ENV,None)
        return
    if (not isinstance(setting,dict) or set(setting)!={'version','json_call_array_cycles'}
            or type(setting['version']) is not int or setting['version']!=1 or type(setting['json_call_array_cycles']) is not bool):
        raise ValueError('Invalid sealed generation recovery protocol')
    if setting['json_call_array_cycles']:
        os.environ[ENV]='1'
    else:
        os.environ.pop(ENV,None)


def detect_array_cycle(text):
    if os.environ.get(ENV)!='1' or not isinstance(text,str) or len(text)<16384:
        return None
    stripped=text.lstrip()
    if stripped.startswith('```'):
        opening,separator,body=stripped.partition('\n')
        if not separator or opening.lower()!='```json' or '```' in body:return None
        stripped=body.lstrip()
    if not stripped.startswith('['):
        return None
    decoder=json.JSONDecoder()
    cursor=1
    calls=[]
    ends=[]
    while cursor<len(stripped):
        while cursor<len(stripped) and stripped[cursor].isspace():cursor+=1
        if cursor>=len(stripped):break
        if stripped[cursor]==']':return None
        try:
            value,end=decoder.raw_decode(stripped,cursor)
        except ValueError:
            break
        if (not isinstance(value,dict) or set(value)!={'name','arguments'}
                or not isinstance(value['name'],str) or not value['name']
                or not isinstance(value['arguments'],dict)):
            return None
        calls.append(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')))
        ends.append(end)
        cursor=end
        while cursor<len(stripped) and stripped[cursor].isspace():cursor+=1
        if cursor>=len(stripped):break
        if stripped[cursor]==']':return None
        if stripped[cursor]!=',':return None
        cursor+=1
    if len(calls)<128:return None
    start=len(calls)-128
    while start>0 and ends[-1]-ends[start-1]<16384:start-=1
    minimum=len(calls)-start
    for period in range(1,17):
        target=max(128,16*period,minimum)
        count=((target+period-1)//period)*period
        if count>min(len(calls),1024):continue
        sample=calls[-count:]
        if sample[period:]!=sample[:-period]:continue
        start=ends[-count-1] if len(ends)>count else 1
        width=ends[-1]-start
        if width<16384:continue
        return {'version':VERSION,'kind':'exact_unfinished_json_call_array_cycle',
                'period_calls':period,'verified_calls':count,'verified_chars':width,
                'minimum_complete_cycles':count//period,
                'environment_action_executed':False}
    return None
