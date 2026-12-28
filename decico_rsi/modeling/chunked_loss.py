"""Exact completion objective with bounded output-projection intermediates."""
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CHUNK_SIZE = 128
VERSION = 'chunked-completion-ce-v1'

def projected_loss(hidden, head, targets, chunk_size=CHUNK_SIZE):
    if chunk_size < 1:
        raise ValueError('positive chunk size required')
    count = (targets != -100).sum()
    if count.item() == 0:
        raise ValueError('No supervised next-token targets')
    def block(h, y):
        logits = head(h)
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                               y.reshape(-1), ignore_index=-100, reduction='sum')
    losses = []
    for start in range(0, hidden.shape[1], chunk_size):
        h = hidden[:, start:start + chunk_size, :]
        y = targets[:, start:start + chunk_size]
        if torch.is_grad_enabled():
            losses.append(checkpoint(block, h, y, use_reentrant=False, preserve_rng_state=True))
        else:
            losses.append(block(h, y))
    return torch.stack(losses).sum() / count

def completion_loss(model, batch):
    labels = batch['labels']
    positions = torch.nonzero((labels[:, 1:] != -100).any(dim=0), as_tuple=False).flatten()
    if positions.numel() == 0:
        raise ValueError('No supervised next-token targets')
    inputs = {k:v for k,v in batch.items() if k != 'labels'}
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    # The production architecture is explicitly supported; do not guess a
    # different model's backbone/auxiliary-loss semantics.
    if getattr(getattr(base, 'config', None), 'model_type', None) not in ('qwen3_5_moe', 'qwen3_5_moe_text'):
        result = model(**inputs, logits_to_keep=positions)
        return F.cross_entropy(result.logits.float().reshape(-1,result.logits.shape[-1]),
                               labels[:,positions+1].reshape(-1),ignore_index=-100)
    context = model._enable_peft_forward_hooks(**inputs) if hasattr(model, '_enable_peft_forward_hooks') else nullcontext()
    with context:
        outputs = base.model(**inputs, return_dict=True)
        hidden = outputs.last_hidden_state[:, positions, :]
        return projected_loss(hidden, base.get_output_embeddings(), labels[:, positions + 1])
