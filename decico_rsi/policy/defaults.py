"""Default mutable policy — the seed. Built from the very module constants and
config the operators used before this refactor, so seeding a PolicyState yields
byte-for-byte identical behaviour to the pre-policy baseline (Phase A: zero
behaviour change). The mutable surface is what the vertical / meta axes touch;
everything not listed in MUTABLE (the evaluator, McNemar alpha, sandbox
whitelist, artifact schemas, code signature) stays outside this object.
"""


def seed(config):
    """Build the default policy doc from current module constants + config.

    Covers four targets, mirroring the four agents of MetaRSI-v1 Eq.29:
      model    -> operators.model_rsi proposal policy (recipe strategist)
      harness  -> operators.harness_rsi proposal policy (six surfaces)
      data     -> BFCL generation policy
      scheduler-> the RSI2-Agent-ish scheduling policy (mix/bandit/gate knobs)
    Imported lazily so this module does not pull the operator graph at import.
    """
    from operators import model_rsi, harness_rsi
    from benchmarks.bfcl_tasks import SYSTEM as GENERATE_SYSTEM
    from strategies import meta_policy
    return {
        'version': 0,
        'model': {
            'derive_system': model_rsi._DERIVE_SYSTEM,
            'recipe_space': __import__('copy').deepcopy(config['recipe_space']),
            'failure_priorities_top': 2,
            'fallback_ladder': list(config['recipe_space']),
            'one_dim_only': not ('failure_weight' in config['recipe_space']),
        },
        'harness': {
            'derive_system': harness_rsi._DERIVE_SYSTEM,
            'propose_system': harness_rsi._PROPOSE_SYSTEM,
            'suboperators': list(harness_rsi.SUBOPERATORS),
            'fallback_map': dict(harness_rsi.FALLBACK_MAP),
            'reject_threshold': 2,
            'near_duplicate': True,
        },
        'data': {
            'script_system': GENERATE_SYSTEM,
            'n_tasks': int(config['synthesis']['n_tasks']),
            'max_repair_rounds': int(config['synthesis']['max_repair_rounds']),
            'sandbox_timeout_s': int(config['synthesis']['sandbox_timeout_s']),
            'near_dup_threshold': float(config['synthesis']['near_dup_threshold']),
            'per_target_cap': int(config['synthesis']['per_target_cap']),
            'synthesis_domains': list(config.get('synthesis_domains',
                                                ['airline', 'telecom'])),
            'contrast_test': True,
            'failure_targets_top': 3,
            'per_round_target': 20,
            'max_generation_attempts': 6,
        },
        'scheduler': {
            'mix_llm': 0.5,
            'bandit_bonus': meta_policy.BONUS,
            'bandit_softmax_temp': meta_policy.SOFTMAX_TEMP,
            'bandit_uniform_floor': meta_policy.UNIFORM_FLOOR,
            'cost_weight': float(config['cost_weight']),
            'qualification': {
                'min_samples': int(config['qualification']['min_samples']),
                'min_tasks': int(config['qualification']['min_tasks']),
                'min_domains': int(config['qualification']['min_domains']),
                'min_failure_types':
                    int(config['qualification']['min_failure_types']),
            },
            'gate_confirm_reruns': int(config.get('gate_confirm_reruns', 2)),
            'gate_fresh_baseline': bool(config.get('gate_fresh_baseline', True)),
            'infra_retries': int(config.get('infra_retries', 1)),
            'improve_tasks': int(config['improve_tasks']),
        },
    }
