"""Explicit Student prior and existing integrity-checked DeciCo training service."""
from pathlib import Path


class DynMeanServices:
    def __init__(self,context):self.context=context

    def prior(self,prompt,directory,seed):
        from common import write_json
        from controller.call_meter import phase
        from modeling import client
        c=self.context
        request={'messages':[{'role':'user','content':prompt}], 'model':c.state['model'],
                 'adapter_path':c.state.get('adapter_path'),'backend':'student','seed':seed}
        write_json(Path(directory)/'request.json',request)
        client.ensure_served(c.state['model'],c.state.get('adapter_path'))
        try:
            with phase('dynmeanbo-prior'):
                message,usage,sha=client.chat(request['messages'],model=c.state['model'],temperature=0,seed=seed,
                    response_format={'type':'json_object'})
        except Exception as exc:
            from modeling.generation_failure import terminal
            failure=terminal(exc)
            if failure is None:raise
            value={'generation_failure':failure}
            write_json(Path(directory)/'generation-failure.json',value)
            return value
        write_json(Path(directory)/'response.json',{**request,'response':message,'usage':usage,'request_sha256':sha})
        if usage.get('finish_reason')!='stop' or not isinstance(message.get('content'),str):
            exc=client.StructuredGenerationError('Incomplete DynMeanBO prior',[message])
            from modeling.generation_failure import terminal
            failure=terminal(exc)
            if failure is None:raise exc
            value={'generation_failure':failure}
            write_json(Path(directory)/'generation-failure.json',value)
            return value
        return message['content']

    def train_recipe(self,recipe,directory,binding):
        import os
        from common import file_sha256
        from controller.state_assets import fingerprint
        from operators import model_rsi
        from controller.assistance_protocol import TrainingHealthRejected
        c=self.context
        gpu=os.environ.get('DECICO_RSI_TRAIN_GPU',str(c.config['training']['gpu']))
        if c.config.get('protocol')!='operator-v1' and gpu!=str(c.config['training']['gpu']):raise ValueError('DynMeanBO training requires the configured GPU')
        if file_sha256(c.state['data_path'])!=binding['pool_sha256'] or fingerprint(c.state)!=binding['parent_assets']:
            raise ValueError('DynMeanBO fixed parent assets changed')
        try:
            candidate,info=model_rsi.run(c.state,c.state['data_path'],c.config,directory,c.iteration,
                c._legacy['recipe_history'],diagnosis=c.diagnosis,model_policy=c._legacy['model_policy'],
                qualification=c._legacy['q'],training_role='model',strict=True,
                recipe_proposal={'recipe':recipe,'derivation':{'source':'dynmeanbo','evidence_scope':'improve',
                    'binding':binding,'rationale':'Gaussian prior mean with exponential decay; bounded EI search'}})
        except (model_rsi.EffectiveDataRejected,TrainingHealthRejected) as exc:
            return {'candidate':None,'reason':type(exc).__name__,'metadata':{'error':str(exc)}}
        return {'candidate':candidate,'metadata':info,'assets':fingerprint(candidate)}
