"""Single-GPU LoRA SPIN, immutable opponent log-probs cached BEFORE optimization."""
import argparse
from pathlib import Path
import math
import random
import time


def finite(value, label):
    if not math.isfinite(float(value)):
        raise RuntimeError('SPIN numerical health failure: '+label)
    return float(value)


def cache_reference(model, examples, directory, binding, device):
    import torch
    from common import digest, write_json
    from modeling.spin_objective import completion_logp
    model.eval()
    cache = {}
    with torch.no_grad():
        for pair in examples:
            identity = pair['pair_id']
            if identity in cache:
                raise ValueError('Duplicate SPIN pair identity')
            cache[identity] = {name:finite(completion_logp(model,pair[name],device).item(),'reference '+name)
                               for name in ('real','generated')}
    write_json(Path(directory)/'opponent-logps.json',dict(binding=binding,encoded_sha256=digest(examples),values=cache))
    return cache


def validation_loss(model, examples, reference, beta, device):
    import torch
    from modeling.spin_objective import completion_logp, spin_loss
    model.eval()
    values = []
    with torch.no_grad():
        for pair in examples:
            policy = [completion_logp(model,pair[n],device) for n in ('real','generated')]
            old = reference[pair['pair_id']]
            values.append(finite(spin_loss(policy[0],policy[1],policy[0].new_tensor(old['real']),
                                          policy[0].new_tensor(old['generated']),beta).item(),'validation loss'))
    if not values:raise ValueError('Empty SPIN validation set')
    return sum(values)/len(values)


def optimize(model, train, validation, reference, params, directory, binding, seed, device):
    import torch
    from common import write_json
    from modeling.spin_objective import completion_logp, spin_loss
    directory=Path(directory)
    before=validation_loss(model,validation,reference,params['beta'],device)
    trainable=[p for p in model.parameters() if p.requires_grad]
    if not trainable:raise ValueError('SPIN has no trainable parameters')
    optimizer=torch.optim.RMSprop(trainable,lr=params['learning_rate'])
    batch=params['effective_batch_size']
    total_steps=math.ceil(len(train)/batch)*params['epochs']
    warmup=int(total_steps*params['warmup_ratio'])
    step=0;receipt=[];losses=[]
    for epoch in range(params['epochs']):
        order=list(range(len(train)));random.Random(seed+epoch).shuffle(order)
        model.train()
        for start in range(0,len(order),batch):
            window=order[start:start+batch]
            optimizer.zero_grad(set_to_none=True)
            if warmup and step < warmup:factor=(step+1)/warmup
            else:factor=(total_steps-step)/max(1,total_steps-warmup)
            for group in optimizer.param_groups:group['lr']=params['learning_rate']*factor
            for index in window:
                pair=train[index];old=reference[pair['pair_id']]
                write_json(directory/'active-pair.json',dict(epoch=epoch,pair_id=pair['pair_id'],optimizer_steps=step))
                real=completion_logp(model,pair['real'],device)
                generated=completion_logp(model,pair['generated'],device)
                loss=spin_loss(real,generated,real.new_tensor(old['real']),real.new_tensor(old['generated']),params['beta'])
                value=finite(loss.detach().item(),'training loss')
                (loss/len(window)).backward()
                losses.append(value)
                receipt.append(dict(epoch=epoch,pair_id=pair['pair_id']))
            grad=torch.nn.utils.clip_grad_norm_(trainable,1.0)
            finite(grad.item(),'gradient norm')
            optimizer.step();step+=1
            if any(not torch.isfinite(p).all().item() for p in trainable):
                raise RuntimeError('SPIN nonfinite trained parameter')
            write_json(directory/'training-progress.json',dict(optimizer_steps=step,total_steps=total_steps,
                       epoch=epoch,consumed_pairs=len(receipt),last_loss=losses[-1]))
            # Evidence-preserving checkpoint; interrupted framework events require explicit inspection.
            if start + len(window) == len(order):
                tmp=directory/'training-state.tmp'
                torch.save(dict(binding=binding,epoch=epoch,next_window=start+len(window),optimizer_steps=step,
                    trainable={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
                    optimizer=optimizer.state_dict()),tmp)
                tmp.replace(directory/'training-state.pt')
    after=validation_loss(model,validation,reference,params['beta'],device)
    write_json(directory/'consumption.json',dict(pairs=receipt,optimizer_steps=step,sampling='complete_epochs_uniform_pairs'))
    return dict(validation_before=before,validation_after=after,optimizer_steps=step,
                mean_training_loss=sum(losses)/len(losses),consumed_pairs=len(receipt))


def base_identity(path):
    """Bind config/index hashes and read-only shard stat signatures (not a full weight hash)."""
    from common import file_sha256
    root=Path(path)
    files=sorted(root.glob('*.safetensors'))
    if not files:raise ValueError('SPIN base Student weight shards missing')
    return dict(config_sha256=file_sha256(root/'config.json'),
        index_sha256=file_sha256(root/'model.safetensors.index.json') if (root/'model.safetensors.index.json').exists() else None,
        shards={p.name:dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in files})


def run(request_path):
    from project_paths import initialize, output_path, save_artifact_directory
    initialize()
    from librsi.deployment import assert_execution_allowed
    assert_execution_allowed()
    import os
    from librsi.deployment import assert_gpu_allowed
    assert_gpu_allowed(int(os.environ.get('CUDA_VISIBLE_DEVICES','-1')),'training')
    from common import read_json, write_json, digest, file_sha256
    from modeling.initialization import adapter_identity
    from librsi.operators.spin_data import encode_pair
    from librsi.operators.spin import verify_opponent
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel,LoraConfig,get_peft_model
    from modeling.device import wait_for_local_gpu,load_single_gpu,assert_single_gpu
    request_path=output_path(request_path);directory=request_path.parent
    request=read_json(request_path);params=request['params'];old=request['opponent']
    if request.get('data_domain') in ('alfworld', 'webshop'):
        from importlib import import_module
        validate_request = import_module('librsi.' + request['data_domain'] + '.spin_samples').validate_request
        from modeling.training_backend import verify_active
        validate_request(request)
        backend_receipt = verify_active()
        if backend_receipt:
            write_json(directory/'training-backend.json', backend_receipt)
    parent_state={k:old[k] for k in ('model','adapter_path') if k in old}
    if verify_opponent(parent_state) != old:raise ValueError('SPIN opponent binding changed')
    tokenizer=AutoTokenizer.from_pretrained(request['base'],local_files_only=True)
    encoded={};dropped=[]
    for role,raw in [('train',request['pairs']),('validation',request['validation'])]:
        encoded[role]=[]
        for pair in raw:
            try:encoded[role].append(encode_pair(tokenizer,pair,params['max_length']))
            except OverflowError as exc:dropped.append(dict(role=role,pair_id=pair['pair_id'],reason=str(exc)))
        if not encoded[role]:raise ValueError('SPIN effective '+role+' pairs empty')
    write_json(directory/'encoding.json',dict(retained={k:len(v) for k,v in encoded.items()},dropped=dropped,
               max_length=params['max_length'],truncation=False))
    if request.get('data_domain') in ('alfworld', 'webshop'):
        from librsi.alfworld.learning_backend import acquire_training_gpu
        acquire_training_gpu(request['base'])
    wait_for_local_gpu(torch.cuda,request['required_free_mib'],request['gpu_wait_minutes'],
        report=lambda status:write_json(directory/'device-status.json',status))
    base_before=base_identity(request['base'])
    from modeling.architecture import validate_weights
    architecture=validate_weights(request['base'],request['base_name'])
    random.seed(request['seed']);torch.manual_seed(request['seed'])
    model=load_single_gpu(AutoModelForCausalLM,request['base'],torch.bfloat16)
    model.config.use_cache=False
    if old.get('adapter_path'):
        cfg=read_json(Path(old['adapter_path'])/'adapter_config.json')
        if (Path(cfg['base_model_name_or_path']).resolve()!=Path(request['base']).resolve()
                or cfg.get('r')!=params['lora_rank'] or cfg.get('lora_alpha')!=params['lora_alpha']
                or cfg.get('lora_dropout',0)!=0 or cfg.get('bias','none')!='none'
                or set(cfg.get('target_modules',[]))!={'q_proj','k_proj','v_proj','o_proj'}):
            raise ValueError('SPIN parent adapter architecture/base differs from sealed settings')
        model=PeftModel.from_pretrained(model,old['adapter_path'],is_trainable=True)
    else:
        model=get_peft_model(model,LoraConfig(r=params['lora_rank'],lora_alpha=params['lora_alpha'],
            lora_dropout=0,bias='none',task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj']))
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):module.p=0.0
    write_json(directory/'device-layout.json',assert_single_gpu(model))
    before_weights={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    binding=dict(request_sha256=digest(request),base=base_before,opponent=old,
                 encoded_sha256=digest(encoded),objective='spin-sigmoid-completion-sum-v1')
    reference=cache_reference(model,encoded['train']+encoded['validation'],directory,binding,'cuda')
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    metrics=optimize(model,encoded['train'],encoded['validation'],reference,params,directory,binding,request['seed'],'cuda')
    moved=any(not torch.equal(before_weights[n],p.detach().cpu()) for n,p in model.named_parameters() if n in before_weights)
    if not moved:raise RuntimeError('SPIN adapter did not move')
    if base_identity(request['base'])!=base_before or verify_opponent(parent_state)!=old:
        raise ValueError('SPIN immutable Student/opponent changed during training')
    adapter=save_artifact_directory(directory/'adapter',lambda folder:model.save_pretrained(folder,safe_serialization=True))
    files={p.name:file_sha256(p) for p in adapter.iterdir() if p.is_file()}
    from importlib.metadata import version
    versions={name:version(name) for name in ('torch','transformers','peft','safetensors')}
    result=dict(dependency_versions=versions,request_sha256=digest(request),opponent=old,health=dict(adapter_moved=moved,finite=True),
        architecture=architecture,adapter=dict(path=str(adapter),sha256=files),**metrics,
        effective_pairs={k:len(v) for k,v in encoded.items()},dropped_pairs=len(dropped),
        reference_policy='frozen_previous_student_precomputed_before_any_update',
        optimizer='RMSprop',parameterization='LoRA',base_identity=base_before)
    write_json(directory/'result.json',result)
    return result


if __name__=='__main__':
    import sys
    sys.dont_write_bytecode=True
    from project_paths import initialize
    initialize()
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--request',required=True)
    args=parser.parse_args();run(args.request)
