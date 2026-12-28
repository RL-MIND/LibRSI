"""Strict static subset adapters. Scores are internal, not official leaderboard scores."""
import ast
import copy
import json
import re
from pathlib import Path
from common import digest, file_sha256

SOURCES = ('bfcl',)


def configured_sources(spec):
    sources = spec.get('sources', [])
    names = [s.get('name') for s in sources]
    if not names or any(name not in SOURCES for name in names) or len(set(names)) != len(names):
        raise ValueError('Configure the BFCL source exactly once')
    return names


def decoded(value):
    return json.loads(value) if isinstance(value, str) else value


def load_records(path):
    text = Path(path).read_text(encoding='utf-8')
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(value,dict):value=[value]
    if not isinstance(value, list) or any(not isinstance(r, dict) for r in value):
        raise ValueError('Expected a JSON array or JSONL objects: ' + str(path))
    return value


def schema(value):
    value = copy.deepcopy(decoded(value))
    aliases = {'int':'integer', 'float':'number', 'str':'string', 'bool':'boolean',
               'dict':'object', 'list':'array', 'tuple':'array'}
    if not isinstance(value, dict):
        raise ValueError('Tool parameter schema must be an object')
    if 'properties' not in value and not isinstance(value.get('type'),str):
        props = value
        value = {'type':'object', 'properties':props,
                 'required':[k for k,v in props.items() if isinstance(v,dict) and v.get('required') is True]}
        for prop in props.values():
            if isinstance(prop,dict): prop.pop('required',None)
    def visit(v):
        if isinstance(v,dict):
            v = {k:visit(x) for k,x in v.items()}
            if isinstance(v.get('type'),str):v['type']=aliases.get(v['type'],v['type'])
        elif isinstance(v,list):v=[visit(x) for x in v]
        return v
    value=visit(value)
    if isinstance(value.get('properties'),str):value['properties']=visit(decoded(value['properties']))
    value.setdefault('type','object')
    value.setdefault('properties',{})
    value.setdefault('required',[])
    if not isinstance(value['properties'],dict) or not isinstance(value['required'],list):
        raise ValueError('Invalid tool properties/required')
    if not set(value['required']) <= set(value['properties']):raise ValueError('Required parameter missing from schema')
    return value


def tools(value):
    value=decoded(value)
    if not isinstance(value,list) or not value:raise ValueError('Expected a nonempty tool list')
    result=[]
    for item in value:
        fn=item.get('function',item)
        name=fn.get('name')
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z_][\w.:-]*',name):raise ValueError('Invalid tool name')
        result.append({'type':'function','function':{'name':name,'description':fn.get('description',''),
                                                      'parameters':schema(fn.get('parameters',{}))}})
    if len({t['function']['name'] for t in result})!=len(result):raise ValueError('Duplicate tool names')
    return result


def literal_calls(text):
    """Only literal keyword calls; no eval, execution, names-as-values or splats."""
    tree=ast.parse(text.strip(),mode='eval').body
    nodes=tree.elts if isinstance(tree,(ast.List,ast.Tuple)) else [tree]
    def name(node):
        if isinstance(node,ast.Name):return node.id
        if isinstance(node,ast.Attribute):return name(node.value)+'.'+node.attr
        raise ValueError('Invalid call name')
    calls=[]
    for node in nodes:
        if not isinstance(node,ast.Call) or node.args or any(k.arg is None for k in node.keywords):
            raise ValueError('Only literal keyword calls supported')
        if len({k.arg for k in node.keywords})!=len(node.keywords):raise ValueError('Duplicate argument')
        calls.append({'name':name(node.func),'arguments':{k.arg:ast.literal_eval(k.value) for k in node.keywords}})
    return calls


def calls(value):
    if isinstance(value,str):
        try:value=json.loads(value)
        except json.JSONDecodeError:return literal_calls(value)
    if isinstance(value,dict):value=[value]
    if not isinstance(value,list):raise ValueError('Invalid calls')
    result=[]
    for item in value:
        if isinstance(item,str):result.extend(literal_calls(item));continue
        if not isinstance(item,dict):raise ValueError('Invalid call object')
        if 'function' in item:
            item=item['function']
            if not isinstance(item,dict):raise ValueError('Call function must be an object')
        if 'name' in item:
            args=decoded(item.get('arguments',item.get('parameters',{})))
            result.append({'name':item['name'],'arguments':args})
        else:
            result.extend({'name':k,'arguments':v} for k,v in item.items())
    if any(not isinstance(c['name'],str) or not isinstance(c['arguments'],dict) for c in result):
        raise ValueError('Call arguments must be objects')
    # Enforce JSON values, rejecting NaN/Infinity and Python set/bytes literals.
    json.dumps(result,allow_nan=False)
    return result


def normalize(source, row, category, truth=None):
    if source not in SOURCES:raise ValueError('Unknown dataset')
    category=category.lower()
    from benchmarks.bfcl_multiturn import CATEGORIES as MULTITURN, normalize as normalize_multiturn
    if category in MULTITURN:
        return normalize_multiturn(row, category, truth)
    if source=='bfcl' and (not category.startswith(('simple_python','multiple','parallel','live_simple','live_multiple','live_parallel','irrelevance','live_irrelevance'))
                          or any(x in category for x in ('multi_turn','exec','java','sql','memory','web_search'))):
        raise ValueError('Unsupported BFCL category: '+category)
    ts=tools(row.get('tools',row.get('function')))
    question=row.get('query',row.get('question'))
    if isinstance(question,str):messages=[{'role':'user','content':question}]
    else:
        if isinstance(question,list) and question and isinstance(question[0],list):
            if len(question)!=1:raise ValueError('Multi-turn execution requires a native runner')
            question=question[0]
        if not isinstance(question,list) or not question:raise ValueError('Missing question')
        messages=[]
        for m in question:
            if m.get('role') not in ('system','user') or not isinstance(m.get('content'),str):
                raise ValueError('Only static system/user inputs supported')
            messages.append({'role':m['role'],'content':m['content']})
    if not any(m['role']=='user' and m['content'].strip() for m in messages):raise ValueError('Empty user query')
    raw=truth if truth is not None else row.get('answers',row.get('ground_truth'))
    if raw is None:raise ValueError('Missing labeled answer; supply answer_path joined by ID')
    expected=calls(raw)
    definitions={t['function']['name']:t['function']['parameters'] for t in ts}
    if any(c['name'] not in definitions for c in expected):raise ValueError('Answer references an unavailable tool')
    if source=='bfcl':
        for c in expected:
            if any(not isinstance(v,list) or not v for v in c['arguments'].values()):
                raise ValueError('BFCL ground_truth must contain nonempty allowed-value lists')
    for c in expected:
        spec=definitions[c['name']]
        if not set(c['arguments']) <= set(spec['properties']):raise ValueError('Answer contains undeclared arguments')
        if not set(spec['required']) <= set(c['arguments']):raise ValueError('Answer misses required arguments')
    uid=str(row.get('id',digest([messages,ts])))
    result = {'domain':source,'benchmark':source,'task_id':source+'-'+digest([category,uid])[:24],
            'original_id':uid,'category':category,'reason_for_call':messages[-1]['content'][:600],
            'messages':messages,'tools':ts,'expected_calls':expected,
            'answer_kind':'allowed_values' if source=='bfcl' else 'exact',
            'unordered':('parallel' in category),
            'explicit_group':row.get('group_id'),
            'prompt_identity':digest([{**m, 'content':' '.join(m['content'].split())} for m in messages]),
            'content_identity':digest([messages,sorted(ts,key=lambda t:t['function']['name'])])}
    if source == 'bfcl':
        from benchmarks.bfcl_official import VERSION
        result['bfcl_scoring'] = VERSION
        result['bfcl_original_tools'] = copy.deepcopy([
            t.get('function', t) for t in decoded(row.get('tools', row.get('function')))])
    return result


def import_source(spec):
    source=spec['name'];result=[];files={};seen=set()
    for entry in spec['files']:
        path=Path(entry['path']).expanduser().resolve()
        if not path.is_file():raise ValueError('Missing local data file: '+str(path))
        files[str(path)]=file_sha256(path)
        answers=None
        if entry.get('answer_path'):
            answer_path=Path(entry['answer_path']).expanduser().resolve()
            entries=load_records(answer_path)
            answers={str(r['id']):r['ground_truth'] for r in entries}
            if len(answers)!=len(entries):raise ValueError('Duplicate answer IDs')
            files[str(answer_path)]=file_sha256(answer_path)
        excluded=entry.get('excluded_ids', {})
        records=load_records(path)
        if not isinstance(excluded,dict) or set(excluded)-{str(r.get('id')) for r in records}:
            raise ValueError('Invalid explicit source exclusions')
        for row in records:
            if str(row.get('id')) in excluded:continue
            if answers is not None and str(row.get('id')) not in answers:raise ValueError('Unmatched answer ID')
            item=normalize(source,row,entry['category'],answers[str(row['id'])] if answers is not None else None)
            if item['task_id'] in seen:raise ValueError('Duplicate source/category/item ID')
            seen.add(item['task_id']);result.append(item)
    if not result:raise ValueError('Empty source: '+source)
    return result,files
