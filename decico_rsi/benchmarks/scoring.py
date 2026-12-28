"""Conservative literal call matching; never executes dataset code."""
import json
from benchmarks.formats import calls


def equal(a,b):
    if isinstance(a,bool) or isinstance(b,bool):return type(a) is type(b) and a==b
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):return a==b
    if type(a) is not type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def matches(row,prediction):
    from benchmarks.bfcl_multiturn import is_multiturn, assess
    if is_multiturn(row):return assess(row,prediction)['valid']
    if row.get('bfcl_scoring'):
        from benchmarks.bfcl_official import VERSION, assess
        if row['bfcl_scoring'] != VERSION:
            raise ValueError('Unknown BFCL scoring identity')
        return assess(row, prediction)['valid']
    if len(prediction)!=len(row['expected_calls']):return False
    specs={t['function']['name']:t['function']['parameters'] for t in row['tools']}
    def match(p,e):
        if p['name']!=e['name'] or not value_valid(p['arguments'],specs[e['name']]):return False
        args,expected=p['arguments'],e['arguments']
        if row['answer_kind']=='exact':return equal(args,expected)
        required=set(specs[e['name']]['required'])
        if not required<=args.keys() or not args.keys()<=expected.keys():return False
        return all(any(equal(args[k],v) for v in choices) if k in args else (k not in required and '' in choices)
                   for k,choices in expected.items())
    if not row['unordered']:return all(match(p,e) for p,e in zip(prediction,row['expected_calls']))
    # Bipartite matching avoids greedy mistakes with overlapping alternatives.
    owners={}
    def assign(e,seen):
        for i,p in enumerate(prediction):
            if i in seen or not match(p,e):continue
            seen.add(i)
            if i not in owners or assign(owners[i],seen):owners[i]=e;return True
        return False
    return all(assign(e,set()) for e in row['expected_calls'])


def value_valid(value, spec):
    kind=spec.get('type')
    valid={'string':lambda:type(value) is str,'integer':lambda:type(value) is int,
           'number':lambda:type(value) in (int,float),'boolean':lambda:type(value) is bool,
           'array':lambda:type(value) is list,'object':lambda:type(value) is dict,
           'null':lambda:value is None}
    if kind is not None and (kind not in valid or not valid[kind]()):return False
    if 'enum' in spec and not any(equal(value,v) for v in spec['enum']):return False
    if kind=='array' and isinstance(spec.get('items'),dict):
        return all(value_valid(v,spec['items']) for v in value)
    if kind=='object':
        if not set(spec.get('required',[]))<=value.keys():return False
        props=spec.get('properties',{})
        if spec.get('additionalProperties') is False and not value.keys()<=props.keys():return False
        return all(value_valid(v,props[k]) for k,v in value.items() if k in props)
    return True


def canonical_answer(row):
    from benchmarks.bfcl_multiturn import is_multiturn, reference_calls
    if is_multiturn(row):return [[reference_calls(row,i)] for i in range(len(row['turns']))]
    if row.get('bfcl_scoring'):
        from benchmarks.bfcl_official import canonical
        return canonical(row)
    definitions={t['function']['name']:t['function']['parameters'] for t in row['tools']}
    result=[]
    for call in row['expected_calls']:
        args=call['arguments']
        if row['answer_kind']=='allowed_values':
            required=definitions[call['name']]['required']
            selected={}
            for k,choices in args.items():
                if k not in required and '' in choices:continue
                prop=definitions[call['name']]['properties'][k]
                valid=[v for v in choices if value_valid(v,prop)]
                if not valid:raise ValueError('No supported type-correct BFCL reference value')
                selected[k]=valid[0]
            args=selected
        if not value_valid(args,definitions[call['name']]):
            raise ValueError('Reference does not conform to supported JSON schema types')
        result.append({'name':call['name'],'arguments':args})
    if not matches(row,result):raise ValueError('Canonical answer fails the internal checker')
    return result


def response_calls(message):
    if message.get('tool_calls'):return calls(message['tool_calls'])
    text=message.get('content')
    if not isinstance(text,str) or not text.strip():raise ValueError('Empty call response')
    return calls(text)
