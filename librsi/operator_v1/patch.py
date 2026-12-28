"""Four-field, evidence-bound Meta-Harness patches using each domain's GEPA codec."""
import copy
import json
from .protocol import COMPONENTS,digest

OPS=('append_system_prompt','set_workflow_steps','set_tool_notes','add_memory_entries','set_memory_entries')
KINDS=('knowledge','positive_pattern','anti_pattern')

class PatchCodec:
    operations=OPS
    def __init__(self,codec_class,artifact,rows,max_active_chars=12000,memory_entries=None):
        self.codec=codec_class(artifact,COMPONENTS,rows);self.parent_id=digest(artifact)
        self.max_active_chars=max_active_chars
        seed=self.codec.seed
        self.parent=dict(append_system_prompt=seed['instructions_extra'],
                        workflow_steps=json.loads(seed['workflow_steps']),tool_notes=json.loads(seed['tool_notes']),
                        memory=memory_entries if memory_entries is not None else
                            [dict(kind='knowledge',content=s) for s in json.loads(seed['memory.entries'])])
        self.artifact(self.parent)
        if [e['content'] for e in self.parent['memory']]!=json.loads(seed['memory.entries']):raise ValueError('Typed memory does not match artifact')
    def artifact(self,genome):
        if set(genome)!=set(self.parent):raise ValueError('Four editable fields required')
        entries=genome['memory']
        if not isinstance(entries,list) or len(entries)>8:raise ValueError('At most eight memories')
        if any(not isinstance(e,dict) or set(e)!={'kind','content'} or e['kind'] not in KINDS or
               not isinstance(e['content'],str) or not e['content'].strip() or len(e['content'])>500 for e in entries):raise ValueError('Invalid typed memory')
        if len({e['content'] for e in entries})!=len(entries):raise ValueError('Duplicate memory')
        encoded={'instructions_extra':genome['append_system_prompt'],
                 'workflow_steps':json.dumps(genome['workflow_steps'],ensure_ascii=False),
                 'tool_notes':json.dumps(genome['tool_notes'],ensure_ascii=False),
                 'memory.entries':json.dumps([e['content'] for e in entries],ensure_ascii=False)}
        if sum(len(v) for v in encoded.values())>self.max_active_chars:raise ValueError('Active field budget exceeded')
        return self.codec.artifact_for(encoded)
    def apply(self,patch,evidence_refs):
        fields={'parent_genome_id','hypothesis','operations','expected_effect','risks','evidence_refs'}
        if set(patch)!=fields or patch['parent_genome_id']!=self.parent_id:raise ValueError('Parent/schema mismatch')
        for key in ('hypothesis','expected_effect'):
            if not isinstance(patch[key],str) or not patch[key].strip() or len(patch[key])>2000:raise ValueError('Missing hypothesis/effect')
        refs=patch['evidence_refs']
        if not isinstance(refs,list) or not refs or len(set(refs))!=len(refs) or not set(refs)<=set(evidence_refs):raise ValueError('Missing diagnosis evidence')
        risks=patch['risks']
        if not isinstance(risks,list) or not 1<=len(risks)<=10 or any(not isinstance(s,str) or not s.strip() or len(s)>1000 for s in risks):raise ValueError('Explicit risks required')
        operations=patch['operations']
        if not isinstance(operations,list) or not 1<=len(operations)<=8:raise ValueError('1..8 operations required')
        genome=copy.deepcopy(self.parent)
        fields=dict(append_system_prompt='append_system_prompt',set_workflow_steps='workflow_steps',set_tool_notes='tool_notes',set_memory_entries='memory')
        for op in operations:
            if not isinstance(op,dict) or set(op)!={'op','value'} or op['op'] not in OPS:raise ValueError('Unsupported operation')
            if op['op']=='add_memory_entries':
                if not isinstance(op['value'],list):raise ValueError('Memory list required')
                genome['memory']+=copy.deepcopy([e for e in op['value'] if e not in genome['memory']])
            else:genome[fields[op['op']]]=copy.deepcopy(op['value'])
            self.artifact(genome)
        if self.artifact(genome)==self.codec.artifact:raise ValueError('No effective change')
        return genome
    def merge(self,left,right):
        self.artifact(left);self.artifact(right);out=copy.deepcopy(self.parent)
        for key in ('append_system_prompt','workflow_steps'):
            a,b,base=left[key],right[key],self.parent[key]
            if a!=base and b!=base and a!=b:raise ValueError('Conflicting '+key)
            out[key]=copy.deepcopy(b if a==base else a)
        notes={};missing=object()
        for tool in set(self.parent['tool_notes'])|set(left['tool_notes'])|set(right['tool_notes']):
            base=self.parent['tool_notes'].get(tool,missing);a=left['tool_notes'].get(tool,missing);b=right['tool_notes'].get(tool,missing)
            if a!=base and b!=base and a!=b:raise ValueError('Conflicting tool note '+tool)
            value=b if a==base else a
            if value is not missing:notes[tool]=copy.deepcopy(value)
        out['tool_notes']=notes
        base,a,b=self.parent['memory'],left['memory'],right['memory']
        if a==base:out['memory']=copy.deepcopy(b)
        elif b==base or a==b:out['memory']=copy.deepcopy(a)
        elif all(e in a and e in b for e in base):out['memory']=copy.deepcopy(a+[e for e in b if e not in a])
        else:raise ValueError('Conflicting memory replacements')
        self.artifact(out);return out
    def displaced(self,genome):
        return [copy.deepcopy(e) for e in self.parent['memory'] if e not in genome['memory']]
