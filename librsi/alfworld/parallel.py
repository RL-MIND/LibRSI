"""Explicit, method-local inference replicas; no GPU discovery or cross-method routing."""
from .evaluation import OpenAICompletion


def validate(config):
    value=config.get('parallel_evaluation')
    if value is None:return None
    if not {'api_bases','workers','action_max_tokens','proposal_max_tokens'} <= set(value) or set(value)-{'api_bases','workers','action_max_tokens','proposal_max_tokens','proposal_request_timeout','proposal_format'}:
        raise ValueError('Explicit replica endpoints, workers and role budgets required')
    endpoints=value['api_bases']
    if not isinstance(endpoints,list) or len(endpoints)!=2 or len(set(endpoints))!=2:
        raise ValueError('Exactly two distinct method-owned replica endpoints required')
    if any(not isinstance(p,str) or not p.startswith('http://127.0.0.1:') for p in endpoints):
        raise ValueError('Only explicitly owned localhost replicas supported')
    for k in ('workers','action_max_tokens','proposal_max_tokens'):
        if type(value[k]) is not int or value[k]<1:raise ValueError('Invalid parallel budget: '+k)
    if value['workers']>8:raise ValueError('At most 8 independent CPU episode workers')
    if 'proposal_request_timeout' in value and (type(value['proposal_request_timeout']) is not int or value['proposal_request_timeout']<600):raise ValueError('Invalid proposal request timeout')
    if value.get('proposal_format') not in (None,'harness_patch_json_schema_v1'):raise ValueError('Unknown proposal format')
    return value


class CompletionPool:
    def __init__(self,settings,model,timeout,*,response_formatter=None):
        self.response_formatter=response_formatter
        self.actors=[OpenAICompletion(url,model,timeout,max_output_tokens=settings['action_max_tokens']) for url in settings['api_bases']]
        self.proposal_format=settings.get('proposal_format')
        self.proposal_timeout=settings.get('proposal_request_timeout')
        self.proposer=OpenAICompletion(settings['api_bases'][1],model,timeout,max_output_tokens=settings['proposal_max_tokens'])
    def lane(self,index):return self.actors[index%len(self.actors)]
    def check(self):
        reports=[c.check() for c in self.actors]
        return {'model':self.actors[0].model,'replicas':reports,'episode_affinity':'row index modulo replica count; fixed within episode'}
    def __call__(self,*args,**kwargs):
        if self.proposal_timeout is not None:kwargs['timeout']=self.proposal_timeout
        if self.proposal_format:
            from .patch_schema import response_format
            kwargs['response_format']=(self.response_formatter or response_format)(args[0])
        return self.proposer(*args,**kwargs)
    def close(self):
        for c in [*self.actors,self.proposer]:c.close()
