"""SPIN sigmoid objective, equivalent to the supplied upstream trainer."""
import torch
import torch.nn.functional as F


def spin_loss(policy_real, policy_generated, opponent_real, opponent_generated, beta=0.1):
    if beta <= 0:
        raise ValueError('SPIN beta must be positive')
    margin = (policy_real - policy_generated) - (opponent_real.detach() - opponent_generated.detach())
    return -F.logsigmoid(beta * margin)


def completion_logp(model, encoded, device):
    """Completion SUM, not mean; exact causal masking, bounded vocabulary projection."""
    from modeling.chunked_loss import completion_loss
    batch = {k:torch.tensor([v], device=device, dtype=torch.long) for k,v in encoded.items()}
    batch['attention_mask'] = torch.ones_like(batch['input_ids'])
    count = (batch['labels'][:,1:] != -100).sum()
    if count.item() == 0:
        raise ValueError('SPIN response has no causal labels')
    return -completion_loss(model, batch) * count
