"""Completion-only LoRA SFT from a sealed baseline or accepted-parent binding.

Health gates require finite loss/gradients, actual adapter weight movement and
bounded improve-validation loss increase. Child adapters remain relative to the
immutable base; optimizer/scheduler state restarts for each logical attempt.
"""

# Establish output containment before importing third-party runtimes.
if __name__ == '__main__':
    import sys as _sys
    _sys.dont_write_bytecode = True
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    from project_paths import initialize as _initialize_output_boundary, PROJECT_ROOT as _PROJECT_ROOT
    _initialize_output_boundary()
    from project_paths import validate_cli_outputs as _validate_cli_outputs
    _validate_cli_outputs('--output', '--adapter-out')
    # posix_spawn inherits its caller's cwd. Keep relative native-library writes
    # inside the checkout even when the controller was invoked elsewhere.
    import os as _os
    _os.chdir(_PROJECT_ROOT)

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

# Also support launching this file directly, as the model operator does.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modeling.encoding import ENCODING_VERSION, CHAT_TEMPLATE_KWARGS, normalize_template_messages

if __name__ == '__main__':
    from librsi.operator_v1.runtime import training_environment_entry
    training_environment_entry(sys.argv[1:])

import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F

MAX_LENGTH = 8192


def validate_training_admission(samples, supervision_role=None):
    """Keep old alignment requirements; BFCL repairs require a rebuilt proof."""
    from benchmarks.repair import VERSION as BFCL_REPAIR_VERSION, validate_training_sample
    for sample in samples:
        version = (sample.get('verification') or {}).get('alignment_version')
        if (sample.get('task', {}).get('domain') == 'webshop' or version == 'webshop-rerest-v1'
                or str(supervision_role).startswith('webshop_')):
            if supervision_role is not None and supervision_role not in ('webshop_student', 'webshop_reflector'):
                raise ValueError('WebShop supervision requires a matching webshop_student or webshop_reflector role')
            from librsi.webshop.learning_samples import validate_sample
            role = 'reflector' if supervision_role == 'webshop_reflector' else 'student'
            validate_sample(sample, role=role)
            continue
        if (sample.get('task', {}).get('domain') == 'alfworld' or version == 'alfworld-rerest-v1'
                or str(supervision_role).startswith('alfworld_')):
            if supervision_role is not None and supervision_role not in ('alfworld_student', 'alfworld_reflector'):
                raise ValueError('ALFWorld supervision requires a matching alfworld_student or alfworld_reflector role')
            from librsi.alfworld.learning_samples import validate_sample
            role = 'reflector' if supervision_role == 'alfworld_reflector' else 'student'
            validate_sample(sample, role=role)
            continue
        if sample.get('origin', '').startswith('rerest_') or version == 'rerest-bfcl-v1':
            from librsi.operators.rerest_samples import validate_sample
            role = 'reflector' if supervision_role == 'rerest_reflector' else 'student'
            validate_sample(sample, role=role)
            continue
        if supervision_role == 'rerest_reflector':
            raise ValueError('Reflector training requires exclusively Reflector samples')
        if sample.get('origin') == 'toolgrad_student' or sample.get('task', {}).get('domain') == 'toolgrad' or version == 'toolgrad-executed-v1':
            from librsi.operators.toolgrad_samples import validate_sample
            validate_sample(sample)
            continue
        if sample.get('category','').startswith('multi_turn_') or version == 'bfcl-multiturn-trajectory-v1':
            from benchmarks.bfcl_multiturn_samples import validate_sample
            validate_sample(sample)
        elif sample.get('origin') == 'bfcl_replay':
            from benchmarks.bfcl_tasks import validate_replay_sample
            validate_replay_sample(sample)
        elif sample.get('origin') == 'bfcl_correction' or version == 'bfcl-parent-correction-v2':
            from benchmarks.bfcl_tasks import validate_correction_sample
            validate_correction_sample(sample)
        elif sample.get('origin') == 'bfcl_teacher_generated' or version == 'bfcl-teacher-intent-v2':
            from benchmarks.bfcl_tasks import validate_sample
            validate_sample(sample)
        elif sample.get('origin') == 'bfcl_repair' or version == BFCL_REPAIR_VERSION:
            # Dispatch by origin as well: changing a repair's tag to a legacy
            # allowlisted value must not bypass its independent verification.
            validate_training_sample(sample)
        elif version not in (2, 'static-v1'):
            raise ValueError('Training requires event-aligned v2 samples or independently verified BFCL repairs; rebuild legacy pools first')


def reject_health(output, code, metrics):
    """Only explicitly observed numerical health failures authorize recipe advice."""
    if output is not None:
        from common import write_json, read_json
        diagnostics = Path(output) / 'sample-diagnostics.json'
        observations = Path(output) / 'training-observations.json'
        write_json(Path(output) / 'health-rejection.json', {
            'failure_code': code, 'metrics': metrics, 'complete_training': False,
            'scope': 'observed_training_health',
            'sample_diagnostics': read_json(diagnostics) if diagnostics.exists() else 'missing',
            'observed_metrics': read_json(observations) if observations.exists() else 'missing'})
    raise RuntimeError('training health rejected: ' + code)


from modeling.chunked_loss import completion_loss


def encode_example(tokenizer, sample, max_length=MAX_LENGTH):
    """Prompt = sample['messages'] rendered with the model's own chat template
    (plus the episode's recorded tool schemas); target = the assistant turn,
    obtained by re-rendering the full conversation through the SAME template
    and taking the suffix after the prompt. This guarantees the trained
    surface form is byte-identical to what vLLM serves at inference.
    Oversized prompts are rejected intact; tool schemas must never be cut."""
    kwargs = {'tokenize': False, **CHAT_TEMPLATE_KWARGS}
    if sample.get('tools'):
        kwargs['tools'] = sample['tools']
    target = sample['target']
    if not target.get('content') and not target.get('tool_calls'):
        raise ValueError('empty target')
    messages = normalize_template_messages(sample['messages'] + [target])
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], add_generation_prompt=True, **kwargs)
    full_text = tokenizer.apply_chat_template(
        messages, **kwargs)
    if not full_text.startswith(prompt_text):
        raise ValueError('template rendered context inconsistently')
    target_text = full_text[len(prompt_text):]
    if not target_text:
        raise ValueError('empty target segment')
    target_ids = tokenizer(target_text, add_special_tokens=False)['input_ids']
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)['input_ids']
    budget = max_length - len(target_ids)
    if budget < 64:
        raise ValueError('target too long for max_length')
    if len(prompt_ids) > budget:
        raise ValueError('prompt too long for max_length; refusing to truncate tool schemas')
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return {'input_ids': input_ids, 'labels': labels}


class PoolDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length=MAX_LENGTH):
        self.encoded = []
        self.dropped = 0
        self.dropped_by_reason = Counter()
        self.dropped_by_domain = Counter()
        self.dropped_by_failure = Counter()
        self.retained_by_domain = Counter()
        self.retained_by_failure = Counter()
        self.sample_metadata = {}
        self.retained_samples = []
        self.encoding_errors = []
        def drop(sample, reason):
            self.dropped += 1
            self.dropped_by_reason[reason] += 1
            self.dropped_by_domain[sample.get('task', {}).get('domain', 'missing')] += 1
            self.dropped_by_failure.update(sample.get('failure_labels') or [])
        for s in samples:
            try:
                enc = encode_example(tokenizer, s, max_length)
            except Exception as exc:
                known = ('empty target', 'template rendered context inconsistently',
                         'empty target segment', 'target too long for max_length',
                         'prompt too long for max_length; refusing to truncate tool schemas')
                reason = str(exc) if str(exc) in known else 'encoding_' + type(exc).__name__
                self.encoding_errors.append({
                    'sample_id': s.get('sample_id'),
                    'domain': s.get('task', {}).get('domain', 'missing'),
                    'exception_type': type(exc).__name__, 'message': str(exc),
                    'reason': reason})
                drop(s, reason)
                continue
            if all(label == -100 for label in enc['labels']):
                drop(s, 'no_supervised_tokens')
                continue
            if len(enc['input_ids']) < 16:
                drop(s, 'sequence_too_short')
                continue
            # failure_labels ride along so the data_mixture recipe dimension
            # can weight samples without touching the encoding path.
            self.encoded.append((s['sample_id'], enc,
                                 tuple(s.get('failure_labels') or ())))
            domain = s.get('task', {}).get('domain', 'missing')
            labels = s.get('failure_labels') or []
            self.retained_by_domain[domain] += 1
            self.retained_by_failure.update(labels)
            self.sample_metadata[s['sample_id']] = {'domain': domain, 'failure_labels': list(labels)}
            self.retained_samples.append(s)

    def diagnostics(self):
        return {'encoding_version': ENCODING_VERSION,
                'encoding_errors': self.encoding_errors,
                'retained': len(self), 'dropped': self.dropped,
                **{key: dict(getattr(self, key)) for key in (
                    'dropped_by_reason', 'dropped_by_domain', 'dropped_by_failure',
                    'retained_by_domain', 'retained_by_failure')}}

    def consumed_coverage(self, ids):
        counts = Counter(ids)
        domains, failures = Counter(), Counter()
        for sid, count in counts.items():
            meta = self.sample_metadata[sid]
            domains[meta['domain']] += count
            for label in meta['failure_labels']:
                failures[label] += count
        return {'sample_counts': dict(counts), 'total_draws': len(ids),
                'distinct_samples': len(counts), 'draws_by_domain': dict(domains),
                'draws_by_failure': dict(failures)}

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, i):
        return self.encoded[i]


def collate(batch, pad_id):
    width = max(len(item['input_ids']) for _, item, _labels in batch)
    input_ids, labels, attn, ids = [], [], [], []
    for sample_id, item, _labels in batch:
        pad = width - len(item['input_ids'])
        input_ids.append(item['input_ids'] + [pad_id] * pad)
        labels.append(item['labels'] + [-100] * pad)
        attn.append([1] * len(item['input_ids']) + [0] * pad)
        ids.append(sample_id)
    return {'ids': ids, 'input_ids': torch.tensor(input_ids),
            'labels': torch.tensor(labels), 'attention_mask': torch.tensor(attn)}


@torch.no_grad()
def eval_loss(model, loader, device, health_output=None):
    model.eval()
    total, count = 0.0, 0
    for full_batch in loader:
        full_batch.pop('ids', None)
        batch = {k: v.to(device) for k, v in full_batch.items()}
        loss = completion_loss(model, batch)
        if not torch.isfinite(loss):
            reject_health(health_output, 'nonfinite_loss', {'stage': 'validation'})
        n = (batch['labels'] != -100).sum().item()
        total += loss.item() * max(1, n)
        count += n
    model.train()
    return total / max(1, count)


def validate_effective_datasets(train_ds, val_ds, output, contract=None):
    """Drop intact overlong samples, then recheck the original admission floors."""
    from common import write_json
    diagnostics = {'train': train_ds.diagnostics(), 'validation': val_ds.diagnostics()}
    unexpected = sum(count for ds in (train_ds, val_ds)
                     for reason, count in ds.dropped_by_reason.items()
                     if reason.startswith('encoding_'))
    missing_domains = {
        name: sorted(set(ds.dropped_by_domain) - set(ds.retained_by_domain))
        for name, ds in (('train', train_ds), ('validation', val_ds))}
    overflow = sum(count for ds in (train_ds, val_ds)
                   for reason, count in ds.dropped_by_reason.items()
                   if 'too long for max_length' in reason)
    effective = None
    if contract is not None:
        if contract.get('supervision_role') in ('rerest_student', 'rerest_reflector', 'alfworld_student', 'alfworld_reflector',
                                               'webshop_student', 'webshop_reflector'):
            from librsi.operators.rerest_samples import readiness
        elif contract.get('supervision_role') == 'toolgrad_student':
            from librsi.operators.toolgrad_samples import readiness
        else:
            from benchmarks.bfcl_data import readiness
        effective = readiness(train_ds.retained_samples + val_ds.retained_samples,
                              set(contract['initial_ids']), contract)
        from benchmarks.training_transition import apply as apply_transition
        effective = apply_transition(effective, contract.get('training_transition'))
        diagnostics['effective_qualification'] = effective
    diagnostics.update(overlong_samples_removed=overflow, truncated_samples=0)
    write_json(Path(output) / 'sample-diagnostics.json', diagnostics)
    if unexpected:
        code = 'sample_encoding_error'
    elif not train_ds or not val_ds:
        code = 'empty_effective_supervision'
    elif any(missing_domains.values()):
        code = 'effective_domain_coverage_lost'
    elif effective is not None and (not effective['qualified'] or not effective.get('training_ready', effective['ready'])):
        code = 'effective_qualification_lost'
    else:
        write_json(Path(output) / 'effective-data-qualification.json', {
            'qualified': True, 'overlong_samples_removed': overflow,
            'train_samples': len(train_ds), 'validation_samples': len(val_ds),
            'qualification': effective})
        return diagnostics
    write_json(Path(output) / 'data-rejection.json', {
        'failure_code': code, 'sample_diagnostics': diagnostics,
        'unexpected_encoding_errors': unexpected, 'missing_domains': missing_domains,
        'deficits': effective['deficits'] if effective else {},
        'overlong_samples_removed': overflow})
    raise ValueError('Training data rejected after filtering: ' + code)


def full_coverage_loader(dataset, pad_id, seed):
    """A seeded permutation per epoch: every retained sample exactly once."""
    return DataLoader(dataset, batch_size=1, shuffle=True,
                      generator=torch.Generator().manual_seed(seed),
                      collate_fn=lambda batch: collate(batch, pad_id))


def loss_weights(dataset, source_weights, priorities=(), factor=2.0):
    """Keep the category/failure objective without dropping or repeating data.

    The mean weight is one. Category weights sum to the configured mass over
    the full epoch; failure priorities are normalized WITHIN each category.
    """
    from benchmarks.training import balanced_weights
    samples = dataset.retained_samples
    if samples and all(s.get('task', {}).get('domain') == 'webshop' for s in samples):
        from librsi.webshop.learning_samples import category_weights
        raw = category_weights(samples, priorities, factor)
    elif samples and all(s.get('task', {}).get('domain') == 'alfworld' for s in samples):
        from librsi.alfworld.learning_samples import category_weights
        raw = category_weights(samples, priorities, factor)
    elif source_weights:
        raw = balanced_weights(samples, source_weights, priorities, factor=factor)
    else:
        raw = [factor if set(priorities) & set(s.get('failure_labels') or []) else 1.0 for s in samples]
    scale = len(samples) / sum(raw)
    return {s['sample_id']: value * scale for s, value in zip(samples, raw)}


def optimize(model, train_ds, train_loader, val_loader, args, out_dir, sample_diagnostics, device):
    """Full-coverage accumulation with durable snapshots at clean updates."""
    from common import write_json
    from modeling.training_checkpoint import save as save_checkpoint, load as load_checkpoint
    accum = max(1, args.batch)
    if args.max_steps != 0:
        raise ValueError('Full-coverage training requires max_steps=0; set complete epochs instead')
    total_steps = math.ceil(len(train_ds) / accum) * args.epochs
    warmup = max(1, int(total_steps * args.warmup_ratio))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        return args.lr * .5 * (1 + math.cos(math.pi * (step-warmup) / max(1,total_steps-warmup)))
    binding = getattr(args, 'checkpoint_binding', None)
    resume = getattr(args, 'resume_checkpoint', None)
    checkpoint_root = Path(out_dir) / 'checkpoints'
    if resume and not binding:
        raise ValueError('Resume requires an immutable training binding')
    if resume:
        progress = load_checkpoint(resume, model, optimizer, binding)
        receipt = progress['receipt'];observed_metrics = progress['observed_metrics']
        loss_before = progress['loss_before'];step = progress['step'];start_epoch = progress['epoch']
    else:
        if binding and (checkpoint_root/'latest.json').exists():
            raise ValueError('Existing checkpoint requires explicit verified resume')
        receipt = {'sampling':'full_coverage_v1','consumed':[],'optimizer_steps':0,
                   'per_step':[],'epochs':[],'expected_train_samples':len(train_ds)}
        loss_before = eval_loss(model,val_loader,device,out_dir)
        observed_metrics = {'steps':[],'epochs':[],'validation_before':loss_before,'validation_after':'missing'}
        step=0;start_epoch=0;progress=None
    write_json(out_dir/'training-observations.json',observed_metrics)
    started=time.time();model.train()
    for epoch in range(start_epoch,args.epochs):
        optimizer.zero_grad(set_to_none=True)
        if progress is not None and epoch==start_epoch:
            epoch_generator_state=progress['epoch_generator_state']
            train_loader.generator.set_state(epoch_generator_state)
            skip=progress['micro'];epoch_ids=list(progress['epoch_ids']);epoch_loss_total=progress['epoch_loss_total']
        else:
            epoch_generator_state=train_loader.generator.get_state() if train_loader.generator is not None else None;skip=0;epoch_ids=[];epoch_loss_total=0.
        def persist(micro):
            if binding:
                save_checkpoint(checkpoint_root,model,optimizer,binding,
                    {'step':step,'epoch':epoch,'micro':micro,'epoch_ids':list(epoch_ids),
                     'epoch_loss_total':epoch_loss_total,'epoch_generator_state':epoch_generator_state,
                     'receipt':receipt,'observed_metrics':observed_metrics,'loss_before':loss_before,
                     'total_steps':total_steps,'accum':accum}, keep=getattr(args, 'checkpoint_keep', None))
        if not resume and epoch==0 and step==0:
            persist(0)
        micro=0
        for micro, full_batch in enumerate(train_loader,1):
            if micro<=skip:continue
            ids=full_batch.pop('ids')
            if len(ids)!=1:raise ValueError('Full-coverage weighting requires microbatch size one')
            for group in optimizer.param_groups:group['lr']=lr_at(step)
            batch={k:v.to(device) for k,v in full_batch.items()}
            write_json(out_dir/'active-training-sample.json',{'epoch':epoch,'micro':micro,'sample_id':ids[0],
                'tokens':int(batch['input_ids'].shape[1]),'target_tokens':int((batch['labels']!=-100).sum()),
                'completed_optimizer_steps':step,'phase':'forward_backward'})
            loss=completion_loss(model,batch)
            if not torch.isfinite(loss):reject_health(out_dir,'nonfinite_loss',{'stage':'training','step':step,'loss_before':loss_before})
            epoch_loss_total+=float(loss.detach())
            weight=getattr(args,'sample_loss_weights',{}).get(ids[0],1.)
            (loss*weight/accum).backward()
            receipt['consumed'].extend(ids);epoch_ids.extend(ids)
            tail=micro==len(train_ds) and micro%accum!=0
            if micro%accum==0 or tail:
                if tail:
                    for p in model.parameters():
                        if p.grad is not None:p.grad.mul_(accum/(micro%accum))
                norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                if not torch.isfinite(norm):reject_health(out_dir,'nonfinite_gradient',{'step':step,'loss_before':loss_before})
                optimizer.step();optimizer.zero_grad(set_to_none=True)
                receipt['per_step'].append({'epoch':epoch,'step':step,'batch':micro%accum if tail else accum})
                record={'epoch':epoch,'optimizer_step':step,'last_microbatch_loss':float(loss.detach()),
                        'grad_norm':float(norm),'learning_rate':optimizer.param_groups[0]['lr']}
                if tail:record['tail']=True
                if tail:receipt['per_step'][-1]['tail']=True
                observed_metrics['steps'].append(record);step+=1
                # Checkpoint precedes the public step receipt. Any failure here
                # retains the previous clean snapshot and never fabricates progress.
                persist(micro)
                write_json(out_dir/'training-observations.json',observed_metrics)
                print(json.dumps({'stage':'training','epoch':epoch,'optimizer_step':step,'total_steps':total_steps,
                                  'loss':float(loss.detach()),'checkpoint_saved':bool(binding)}),flush=True)
        expected=Counter(sid for sid,_enc,_labels in train_ds.encoded)
        if Counter(epoch_ids)!=expected or any(n!=1 for n in expected.values()):raise RuntimeError('Incomplete or duplicate training coverage')
        receipt['epochs'].append({'epoch':epoch,'samples':len(epoch_ids),'distinct_samples':len(set(epoch_ids)),'complete':True})
        observed_metrics['epochs'].append({'epoch':epoch,'microbatches':micro,'mean_microbatch_loss':epoch_loss_total/max(1,micro)})
        receipt['optimizer_steps']=step
        write_json(out_dir/'training-coverage.json',receipt);write_json(out_dir/'training-observations.json',observed_metrics)
        sample_diagnostics['consumed']=train_ds.consumed_coverage(receipt['consumed'])
        write_json(out_dir/'sample-diagnostics.json',sample_diagnostics)
        progress=None
    if step!=total_steps:raise RuntimeError(f'schedule incomplete: {step} != {total_steps}')
    return receipt,observed_metrics,step,started,loss_before


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--resume-checkpoint', default=None, help='Explicit hash-bound clean-update snapshot')
    ap.add_argument('--checkpoint-keep', type=int, default=None, help='Keep the most recent N training checkpoints')
    ap.add_argument('--initialization-json', default=None, help='Controller-sealed starting weights')
    ap.add_argument('--pool', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--lora-rank', type=int, default=16)
    ap.add_argument('--lora-alpha', type=int, default=32)
    ap.add_argument('--lora-dropout', type=float, default=0.05)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--failure-weight', type=float, default=2.0)
    ap.add_argument('--warmup-ratio', type=float, default=0.05)
    ap.add_argument('--max-length', type=int, default=MAX_LENGTH)
    ap.add_argument('--max-val-loss-increase', type=float, default=0.05)
    ap.add_argument('--data-mixture', default='uniform',
                    choices=['uniform', 'failure_weighted'],
                    help='failure_weighted reweights loss within each category; every sample is still visited')
    ap.add_argument('--failure-priorities', default='',
                    help='comma-separated failure types whose supervised loss is weighted')
    ap.add_argument('--seed', type=int, default=917)
    ap.add_argument('--source-weights', default='{}')
    ap.add_argument('--effective-data-contract', required=True,
                    help='Path to controller-sealed original qualification and new-data requirements')
    ap.add_argument('--gpu-min-free-mb', type=int, default=60000)
    ap.add_argument('--gpu-training-reserve-mb', type=int, default=8192)
    ap.add_argument('--gpu-wait-minutes', type=float, default=30)
    ap.add_argument('--adapter-out', default=None,
                    help='project-local directory for the adapter binaries')
    args = ap.parse_args()
    if args.checkpoint_keep is not None and args.checkpoint_keep < 2:
        ap.error('Checkpoint retention must keep at least two generations')
    if args.max_steps != 0 or args.epochs < 1 or args.batch < 1 or not math.isfinite(args.failure_weight) or not 1 <= args.failure_weight <= 4:
        ap.error('Full coverage requires max_steps=0, positive epochs/batch and failure weight in [1,4]')
    if args.lora_rank < 1 or args.lora_alpha < 1 or not 0 <= args.lora_dropout < 1:
        ap.error('LoRA rank/alpha must be positive; dropout must be in [0, 1)')
    from project_paths import output_path
    out_dir = output_path(args.output, label='training output')
    args.adapter_out = str(output_path(args.adapter_out or out_dir / 'adapter', label='adapter output'))
    out_dir.mkdir(parents=True, exist_ok=True)

    from modeling.storage import verify_adapter_storage
    from common import write_json
    write_json(out_dir / 'storage-preflight.json', verify_adapter_storage(
        args.adapter_out or out_dir / 'adapter'))

    from modeling.initialization import attach, verify as verify_initialization
    initialization = (json.loads(args.initialization_json) if args.initialization_json else
                      {'mode': 'baseline', 'source': 'baseline', 'adapter_path': None, 'adapter_sha256': None,
                       'reason': 'explicit_baseline'})
    verify_initialization(initialization)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from modeling.training_backend import verify_active
    backend_receipt = verify_active()
    if backend_receipt:
        write_json(out_dir / "training-backend.json", backend_receipt)
    from modeling.architecture import validate_weights
    from common import BASE_MODEL_NAME
    write_json(out_dir / 'architecture.json', validate_weights(args.base, BASE_MODEL_NAME))

    from learning.ordered_pool import load as load_learning_pool
    samples = load_learning_pool(args.pool)
    effective_contract = json.loads(Path(args.effective_data_contract).read_text(encoding='utf-8'))
    validate_training_admission(samples, effective_contract.get('supervision_role'))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from common import is_validation_group
    groups = effective_contract.get('validation_groups')
    train_samples = [s for s in samples if not is_validation_group(s['split_group'], groups)]
    val_samples = [s for s in samples if is_validation_group(s['split_group'], groups)]
    if not train_samples or not val_samples:
        raise ValueError('train/validation split empty')

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    train_ds = PoolDataset(train_samples, tokenizer, args.max_length)
    val_ds = PoolDataset(val_samples, tokenizer, args.max_length)
    effective_contract = json.loads(Path(args.effective_data_contract).read_text(encoding='utf-8'))
    from librsi.operator_v1.runtime import verify_consumption
    verify_consumption(train_ds.retained_samples, out_dir)
    sample_diagnostics = validate_effective_datasets(train_ds, val_ds, out_dir, effective_contract)
    priorities = {p for p in args.failure_priorities.split(',') if p}
    args.sample_loss_weights = loss_weights(train_ds, json.loads(args.source_weights),
        priorities if args.data_mixture == 'failure_weighted' else (), args.failure_weight)
    mixture_stats = {'sampling': 'full_coverage_v1', 'source_weights': json.loads(args.source_weights),
                     'weighting': 'normalized_loss_within_source', 'sample_loss_weights': args.sample_loss_weights}
    from modeling.device import (memory_requirement, wait_for_local_gpu,
                                  load_single_gpu, assert_single_gpu)
    from common import write_json
    required_mib = memory_requirement(args.base, args.gpu_min_free_mb,
                                      args.gpu_training_reserve_mb)
    def report_gpu(status):
        status = {**status, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
        write_json(out_dir / 'device-status.json', status)
        print(json.dumps(status), flush=True)
    if os.environ.get('LIBRSI_ALFWORLD_TRAIN_GPU'):
        from librsi.alfworld.learning_backend import acquire_training_gpu
        acquire_training_gpu(args.base)
    wait_for_local_gpu(torch.cuda, required_mib, args.gpu_wait_minutes, report=report_gpu)
    model = load_single_gpu(AutoModelForCausalLM, args.base, torch.bfloat16)
    placement = assert_single_gpu(model)
    write_json(out_dir / 'device-layout.json', {
        'stage': 'base_loaded', 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'required_free_mib': required_mib, **placement})
    model.config.use_cache = False
    model = attach(model, initialization, rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)
    before_adapter = {n: p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    placement = assert_single_gpu(model)
    write_json(out_dir / 'device-layout.json', {
        'stage': 'lora_ready', 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'required_free_mib': required_mib, **placement})
    # LoRA + gradient checkpointing: make embedding outputs require grad and
    # use non-reentrant checkpointing, otherwise the loss has no grad_fn
    # (classic PEFT + frozen-embeddings failure).
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    train_loader = full_coverage_loader(train_ds, pad_id, args.seed)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            collate_fn=lambda b: collate(b, pad_id))

    from common import digest, file_sha256
    components = {name:file_sha256(Path(__file__).parent/name) for name in
                  ['train.py','chunked_loss.py','training_checkpoint.py','encoding.py','initialization.py']}
    settings = {k:v for k,v in vars(args).items() if k not in ('resume_checkpoint','output','adapter_out','effective_data_contract')}
    args.checkpoint_binding = {'version':'chunked-checkpoint-training-v1','pool_sha256':file_sha256(args.pool),
        'components':components,'settings_sha256':digest(settings),'effective_contract_sha256':file_sha256(args.effective_data_contract),
        'train_ids_sha256':digest([s['sample_id'] for s in train_ds.retained_samples]),
        'validation_ids_sha256':digest([s['sample_id'] for s in val_ds.retained_samples]),
        'initialization':initialization}
    write_json(out_dir/'checkpoint-binding.json', args.checkpoint_binding)
    device = 'cuda'
    receipt, observed_metrics, step, started, loss_before = optimize(
        model, train_ds, train_loader, val_loader, args, out_dir, sample_diagnostics, device)

    loss_after = eval_loss(model, val_loader, device, out_dir)
    observed_metrics['validation_after'] = loss_after
    write_json(out_dir / 'training-observations.json', observed_metrics)
    verify_initialization(initialization)
    moved = any(not torch.equal(before_adapter[n], p.detach().cpu())
                for n,p in model.named_parameters() if n in before_adapter)
    health = {'loss_before': loss_before, 'loss_after': loss_after,
              'adapter_moved': moved,
              'val_loss_increase': loss_after - loss_before}
    if not moved:
        reject_health(out_dir, 'adapter_not_updated', health)
    if loss_after - loss_before > args.max_val_loss_increase:
        reject_health(out_dir, 'validation_regression', health)

    from project_paths import save_artifact_directory
    adapter_dir = save_artifact_directory(args.adapter_out or out_dir / 'adapter',
        lambda directory: model.save_pretrained(directory, safe_serialization=True))
    save_artifact_directory(out_dir / 'tokenizer', tokenizer.save_pretrained)
    from common import file_sha256
    adapter_files = {p.name: file_sha256(p) for p in
                    sorted(adapter_dir.iterdir()) if p.is_file()}
    result = {'health': health, 'initialization': initialization, 'train_samples': len(train_ds),
              'val_samples': len(val_ds),
              'adapter': {'path': str(adapter_dir), 'sha256': adapter_files},
              'max_length': args.max_length,
              'dropped': train_ds.dropped + val_ds.dropped, 'receipt': receipt,
              'seconds': round(time.time() - started, 1),
              'recipe': {'lr': args.lr, 'batch': args.batch,
                         'epochs': args.epochs,
                         'max_steps': args.max_steps, 'failure_weight': args.failure_weight,
                         'actual_optimizer_steps': step,
                         'data_mixture': args.data_mixture,
                         'failure_priorities': sorted(priorities)},
              'mixture_stats': mixture_stats,
              'sample_diagnostics': sample_diagnostics,
              'observed_metrics': observed_metrics,
              'base': args.base}
    write_json(out_dir / 'result.json', result)
    print(json.dumps({'status': 'ok', **health, 'steps': step}))


if __name__ == '__main__':
    main()
