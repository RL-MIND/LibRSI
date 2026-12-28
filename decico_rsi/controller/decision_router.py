"""Numerical selection of already legal actions; LLMs author the contents."""
from common import digest
from controller import belief, belief_events
from controller.belief_store import BeliefStore

DEFAULTS = {"outer": "thompson", "inner": "thompson"}
MODES = {"thompson", "mean", "fixed", "teacher_first", "random"}


def tree_enabled(config):
    """Explicit versioned opt-in; legacy V3/V4 receipts are not reinterpreted."""
    # Fixed single-operator Student-only reproductions do not run DeciCo routing.
    selector = (config.get('librsi') or {}).get('selector', {}).get('name')
    if (config.get('inference_mode') == 'student_only'
            and selector in ('harness_only', 'model_only')
            and config.get('operator_assistance', {}).get('enabled') is False):
        return False
    from controller.assistance_protocol import settings as assistance_settings
    if not assistance_settings(config)['enabled']:
        return False
    cfg = config.get('fixed1', {})
    if not isinstance(cfg, dict):
        raise ValueError('fixed1 must be an object')
    if 'decision_tree_version' not in cfg:
        return False
    from controller.assistance_protocol import is_v4
    if type(cfg['decision_tree_version']) is not int or cfg['decision_tree_version'] not in (1, 2):
        raise ValueError('Supported fixed1.decision_tree_version values are 1 and 2')
    if not is_v4(config) or cfg.get('posterior_grouping') != 'failure':
        raise ValueError('Decision tree requires protocol 4 and posterior_grouping=failure')
    return True


def contextual_enabled(config):
    return tree_enabled(config) and config['fixed1']['decision_tree_version'] == 2


def inner_reward_settings(config):
    from controller.assistance_protocol import settings as assistance_settings
    if not assistance_settings(config)['enabled']:
        return None
    from controller import inner_reward
    cfg = inner_reward.settings(config)
    if cfg is not None and not contextual_enabled(config):
        raise ValueError('Fixed-3 inner reward requires protocol 4 and decision_tree_version=2')
    return cfg


def settings(config):
    raw = config.get("bayesian", {})
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS):
        raise ValueError("Unknown Bayesian settings")
    result = {**DEFAULTS, **raw}
    if any(v not in MODES for v in result.values()):
        raise ValueError("Unsupported Bayesian selection mode")
    if 'random' in result.values() and not tree_enabled(config):
        raise ValueError('Random control requires decision_tree_version=1 or 2')
    return result


def enabled(config):
    from controller.assistance_protocol import uses_bayesian_routing
    return uses_bayesian_routing(config)


def store(config, run_root):
    from controller.assistance_protocol import is_v4
    namespace = {"seed": config["seed"], "modes": settings(config), "prior": [1, 1]}
    if is_v4(config):
        namespace.update(protocol=4, grouping=config['fixed1']['posterior_grouping'])
    if tree_enabled(config):
        namespace.update(contract=belief_events.TREE_CONTRACT_VERSION,
                         decision_tree_version=1, conditioning='node_failure_action',
                         context_role='audit_only', measurements='non_bernoulli_local_formal_v1',
                         outcome_unit='one_binary_label_per_logical_action',
                         outer_feedback_contract=belief_events.OUTER_FEEDBACK_CONTRACT)
    if contextual_enabled(config):
        from controller import contextual_belief as contextual
        namespace.update(contract=contextual.CONTRACT_VERSION, decision_tree_version=2,
                         context_role='observed_features_and_audit_metadata',
                         reward_conditioning='family_action_failure_observed_state_domain_stage',
                         reward_feature_schema=contextual.FEATURE_SCHEMA,
                         reward_prior_precision=contextual.PRIOR_PRECISION,
                         reward_noise_variance=contextual.NOISE_VARIANCE,
                         reward_actions={key: list(value) for key, value in contextual.HEAD_ACTIONS.items()},
                         reward_unit='one_realized_gain_likelihood_per_action_or_joint_pool')
    inner = inner_reward_settings(config)
    if inner is not None:
        from controller import inner_reward
        namespace.update(contract=inner_reward.CONTRACT_VERSION, inner_reward=inner,
                         reward_unit='separate_local_action_and_formal_action_or_joint_pool_likelihoods')
    if config.get('bfcl_only'):
        namespace['bfcl_solver_profile'] = config['bfcl_only']['profile']
    from controller.candidate_batch import settings as batch_settings
    namespace['candidate_batch'] = batch_settings(config)
    return BeliefStore(run_root, namespace)


def choose(config, run_root, *, decision_id, node, counts, legal_actions, seed,
           context=None, forced_reason=None):
    if not enabled(config):
        raise ValueError("Bayesian routing requires assistance protocol 3")
    actions = list(legal_actions)
    if not actions or any(not isinstance(a, str) or not a for a in actions) or len(set(actions)) != len(actions):
        raise ValueError("Expected a nonempty list of distinct legal actions")
    from controller.assistance_protocol import is_v4
    grouping = config.get('fixed1', {}).get('posterior_grouping', 'node') if is_v4(config) else 'failure'
    group = {'node': node, 'primary_failure': 'pooled'} if grouping == 'node' else belief_events.group(node, counts)
    mode = settings(config)["outer" if node == "outer.operator" else "inner"]
    sampling_seed = int(digest([seed, str(decision_id), node])[:16], 16)
    request = {"decision_id": str(decision_id), "node": node, "group": group,
               "legal_actions": actions, "seed": seed, "mode": mode,
               "context": context, "forced_reason": forced_reason}
    tree = tree_enabled(config)
    if tree:
        request.update(decision_tree_version=1, success_contract=belief_events.success_contract(node),
                       context_role='audit_only', conditioning='node_failure_action')
    contextual_mode = contextual_enabled(config)
    reward_features = reward_head = None
    if contextual_mode:
        from controller import contextual_belief as contextual
        from controller import inner_reward
        # Bind all simultaneous BFCL symptoms to the observed counts, not a
        # free-form LLM explanation or just the single dominant failure.
        context = dict(context or {})
        if not isinstance(context.get('learning_context'), dict):
            raise ValueError('Contextual selection requires context.learning_context object')
        learning = dict(context['learning_context'])
        learning['bfcl_failure_counts'] = {k:v for k,v in (counts or {}).items()
            if k in belief_events.BFCL_FAILURE_TYPES and type(v) is int and v > 0}
        context['learning_context'] = learning
        request['context'] = context
        reward_head = contextual.head(node)
        selection_target = inner_reward.selection_target(reward_head, inner_reward_settings(config) is not None)
        if any(action not in contextual.HEAD_ACTIONS[reward_head] or action == 'background_pool' for action in actions):
            raise ValueError('Illegal contextual action for this decision family')
        reward_features = contextual.features(node, group['primary_failure'],
                                             (context or {}).get('learning_context'))
        request.update(decision_tree_version=2, context_role='observed_features_and_audit_metadata',
                       selection_target=selection_target, reward_head=reward_head,
                       reward_features=reward_features)
    db = store(config, run_root)

    def select():
        posteriors = db.snapshot(group, actions)
        values = {}
        probabilities = {}
        reward_posterior = None
        if contextual_mode:
            reward_posterior = db.reward_posterior(reward_head, actions, reward_features,
                sampling_seed if mode == 'thompson' and len(actions) > 1 and not forced_reason else None,
                frozen_snapshot=(context or {}).get('posterior_snapshot'))
        if forced_reason:
            if len(actions) != 1:
                raise ValueError("A forced choice must identify exactly one legal action")
            action, source = actions[0], forced_reason
        elif len(actions) == 1:
            action, source = actions[0], "single_legal"
        elif mode == "thompson":
            if contextual_mode:
                values = reward_posterior['samples']
                action = max(actions, key=values.__getitem__)
            else:
                action, values = belief.sample(actions, posteriors, sampling_seed)
            source = "thompson"
        elif mode == "mean":
            action = max(actions, key=lambda a: reward_posterior['actions'][a]['predicted_mean']
                         if contextual_mode else posteriors[a]['mean'])
            source = "posterior_mean"
        elif mode == "random":
            action, probabilities = belief.uniform(actions, sampling_seed)
            source = "uniform_random"
        elif mode == "teacher_first":
            action = next((a for a in actions if a.startswith("teacher")), actions[0])
            source = "teacher_first"
        else:
            action, source = actions[0], "fixed_order"
        decision = {"decision_id": str(decision_id), "node": node, "group": group,
                "action": action, "source": source, "legal_actions": actions,
                "posterior": posteriors, "samples": values, "seed": sampling_seed,
                "requested_seed": seed,
                "input_sha256": digest(request)}
        if tree:
            decision.update(decision_tree_version=1, status='selected',
                            success_contract=request['success_contract'], context=context,
                            context_role='audit_only', conditioning='node_failure_action',
                            selection_probabilities=probabilities)
        if contextual_mode:
            decision.update(decision_tree_version=2, context_role=request['context_role'],
                            selection_target=selection_target, reward_head=reward_head,
                            reward_features=reward_features, reward_posterior=reward_posterior,
                            beta_role='node_failure_local_success_audit_not_gain_selection')
            if selection_target == inner_reward.TARGET:
                decision.update(local_evidence_role='verified_internal_reward_channel',
                                reward_scale=inner_reward_settings(config))
        return decision

    return db.choose(request, select)


def observe(config, run_root, decision, success, *, reason, evidence=None):
    return store(config, run_root).observe(decision, success, reason, evidence)


def record_measurement(config, run_root, decision, kind, payload):
    """One immutable measurement of each kind per logical action; never a label."""
    if not tree_enabled(config):
        raise ValueError('Structured measurements require decision_tree_version=1 or 2')
    return store(config, run_root).record_measurement(decision, kind, payload)


def record_reward(config, run_root, decision, observation_id, reward, *, evidence=None):
    if not contextual_enabled(config):
        raise ValueError('Formal reward learning requires decision_tree_version=2')
    return store(config, run_root).record_reward(decision, observation_id, reward, evidence=evidence)


def record_joint_reward(config, run_root, components, observation_id, reward, *, evidence=None):
    if not contextual_enabled(config):
        raise ValueError('Joint formal reward learning requires decision_tree_version=2')
    return store(config, run_root).record_joint_reward(components, observation_id, reward, evidence=evidence)
