"""Slow float32 GDN recurrence for small synthetic correctness probes only."""
import math


def recurrent_reference(q, k, v, g, beta, initial_state, offsets):
    import torch
    # Inputs: [1,T,H,K/V], state: [N,HV,V,K], log-decay g: [1,T,HV].
    q, k, v, g, beta = [x.float() for x in (q, k, v, g, beta)]
    hq, hv = q.shape[2], v.shape[2]
    if q.shape[0] != 1 or hv % hq or k.shape[2] != hq:
        raise ValueError('Unsupported synthetic GDN head layout')
    q = q.repeat_interleave(hv // hq, dim=2)
    k = k.repeat_interleave(hv // hq, dim=2)
    output = torch.empty_like(v, dtype=torch.float32)
    states = []
    for index, (start, stop) in enumerate(zip(offsets, offsets[1:])):
        state = initial_state[index].float().clone()
        for token in range(start, stop):
            state = state * g[0, token].exp()[:, None, None]
            key = k[0, token]
            prediction = torch.einsum('hvk,hk->hv', state, key)
            delta = (v[0, token] - prediction) * beta[0, token, :, None]
            state = state + delta[:, :, None] * key[:, None, :]
            output[0, token] = torch.einsum('hvk,hk->hv', state, q[0, token]) / math.sqrt(q.shape[-1])
        states.append(state)
    return output, torch.stack(states)


def relative_error(actual, expected):
    import torch
    if actual.shape != expected.shape or not torch.isfinite(actual).all():
        raise ValueError('Non-finite or shape-invalid GDN result')
    return float(torch.linalg.vector_norm(actual.float() - expected.float()) /
                 torch.linalg.vector_norm(expected.float()).clamp_min(1e-8))
