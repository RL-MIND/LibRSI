"""BFCL budget-v3: one final guard for every attempt, including repairs."""
VERSION = 'bfcl-role-output-budget-v3'
EXECUTION_ROLES = frozenset({'production', 'execution', 'transfer', 'simulator', 'user-simulator', 'user_simulator'})

def capped_payload(payload, role='prepare', backend='student'):
    cap = 4096 if role in EXECUTION_ROLES or payload.get('tools') else 8192
    prior = payload.get('max_tokens', payload.get('max_completion_tokens'))
    if prior is not None and (type(prior) is not int or prior < 1):
        raise ValueError('max_tokens must be a positive integer')
    result = dict(payload)
    result.pop('max_completion_tokens', None)
    result['max_tokens'] = min(cap, prior) if prior is not None else cap
    return result
