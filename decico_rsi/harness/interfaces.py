"""Observed per-case BFCL interfaces, without silently replacing same-name tools."""
import copy
from common import digest


def merge_contexts(cases):
    result = {}
    for domain, case_ref, context in cases:
        if domain != 'bfcl':
            result.setdefault(domain, copy.deepcopy(context))
            continue
        merged = result.setdefault(domain, {'policy': context.get('policy', ''),
            'tools': {}, 'tool_parameters': {}, 'tool_variants': {}, 'case_interfaces': {}})
        merged.setdefault('case_policies', {})[str(case_ref)] = context.get('policy','')
        if merged['policy'] != context.get('policy', ''):
            from benchmarks.runtime import STATIC_POLICY
            from benchmarks.bfcl_multiturn import POLICY
            mixed = 'BFCL has two execution contracts: static tasks predict one JSON call array without execution; multi-turn tasks execute JSON call arrays against a persistent simulated state and terminate each user turn with [] or clarification. Follow the per-case policy and currently available tools.'
            if merged['policy'] not in (STATIC_POLICY,POLICY,mixed) or context.get('policy','') not in (STATIC_POLICY,POLICY):
                raise ValueError('BFCL observed immutable policies disagree')
            merged['policy'] = mixed
        interface = {'tools': context.get('tools', {}),
                     'tool_parameters': context.get('tool_parameters', {})}
        merged['case_interfaces'][str(case_ref)] = digest(interface)
        for name, description in interface['tools'].items():
            variant = {'description': description,
                       'parameters': interface['tool_parameters'].get(name, {})}
            identity = digest(variant)
            variants = merged['tool_variants'].setdefault(name, [])
            if not any(v['sha256'] == identity for v in variants):
                variants.append({'sha256': identity, **copy.deepcopy(variant)})
            merged['tools'][name] = description if len(variants) == 1 else (
                'Multiple observed signatures; inspect tool_variants. '
                'Use a generic surface rather than a name-only tool_update.')
            if len(variants) == 1:
                merged['tool_parameters'][name] = copy.deepcopy(variant['parameters'])
            else:
                merged['tool_parameters'].pop(name, None)
    return result
