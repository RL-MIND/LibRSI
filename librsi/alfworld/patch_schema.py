"""Generation grammar for the existing restricted HarnessPatch protocol.
No patch repair: the original PatchCodec remains the semantic authority.
"""
import json

def contract_from_messages(messages):
 prompt=messages[-1]['content']
 _,sep,text=prompt.partition('\n')
 if not sep:raise ValueError('Missing explicit Meta Harness proposal contract')
 contract=json.loads(text)
 required={'parent_genome_id','hypothesis','operations','expected_effect','risks','evidence_refs'}
 if set(contract['required_fields'])!=required:raise ValueError('Unexpected patch protocol')
 if not contract['evidence']:raise ValueError('Patch requires Improve evidence')
 return contract

def response_format(messages):
 c=contract_from_messages(messages)
 def obj(properties):return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}
 def text(limit):return {'type':'string','minLength':1,'maxLength':limit}
 def array(item,minimum,maximum):return {'type':'array','items':item,'minItems':minimum,'maxItems':maximum}
 memory=obj({'kind':{'type':'string','enum':c['memory_kinds']},'content':text(500)})
 operations=[]
 for op in c['operations']:
  if op=='set_workflow_steps':value=array(text(600),0,10)
  elif op=='set_tool_notes':value={'type':'object','additionalProperties':{'type':'string','maxLength':3000}}
  else:value={'type':'string','maxLength':8000} if op=='append_system_prompt' else array(memory,0,8)
  operations.append(obj({'op':{'type':'string','enum':[op]},'value':value}))
 schema=obj({'parent_genome_id':{'type':'string','enum':[c['parent_genome_id']]},
  'hypothesis':text(2000),'operations':array({'anyOf':operations},1,8),
  'expected_effect':text(2000),'risks':array(text(1000),1,10),
  'evidence_refs':array({'type':'string','enum':[x['ref'] for x in c['evidence']]},1,len(c['evidence']))})
 return {'type':'json_schema','json_schema':{'name':'alfworld_harness_patch_v1','strict':True,'schema':schema}}
