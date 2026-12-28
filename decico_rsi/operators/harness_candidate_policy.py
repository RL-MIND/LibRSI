"""Evidence-scoped proposal construction. No selection/audit feedback enters here."""
import copy
from collections import Counter

from common import digest
from harness import manager


def focus_bundle(bundle, diagnosis, trials, target_domains):
    available = set(target_domains) & set(bundle['immutable_domain_contexts'])
    if not available:
        raise ValueError('No observed development target domain available')
    failures = Counter(row['domain'] for row in diagnosis.get('evidence', [])
                       if row.get('failure_labels') or row.get('benchmark_resolved') is False)
    attempted = Counter(d for t in trials for d in
                        (t.get('info', {}).get('proposal') or {}).get('target_domains', []))
    # Prefer current failure coverage, discounting already explored domains.
    # This routing uses only the fixed development panel and completed trials.
    domain = min(available, key=lambda d: (-failures[d] / (1 + attempted[d]), d))
    result = copy.deepcopy(bundle)
    result['immutable_domain_contexts'] = {domain: result['immutable_domain_contexts'][domain]}
    result['current_artifact'] = manager.for_domain(result['current_artifact'], domain)
    refs = {}
    for key, value in result['references'].items():
        if key in ('initial_diagnosis', 'current_diagnosis'):
            evidence = [r for r in value.get('evidence', []) if r.get('domain') == domain]
            refs[key] = {'evidence': evidence,
                         'counts': dict(Counter(f for r in evidence for f in r.get('failure_labels', []))),
                         'scope': 'development_improve_only; selected domain'}
        elif value.get('domain') == domain:
            refs[key] = value
        elif key.startswith('attempt:') and domain in (value.get('proposal') or {}).get('target_domains', []):
            refs[key] = value
    result['references'] = refs
    result['attempt_ledger'] = [r for r in result.get('attempt_ledger', [])
                               if domain in (r.get('target_domains') or [])]
    result['fixed3_focus'] = {'domain': domain, 'eligible_domains': sorted(available),
        'development_failure_counts': dict(failures), 'completed_domain_attempts': dict(attempted),
        'rule': 'highest observed failure count / (1 + prior domain attempts); stable domain tie-break'}
    result['scope_rule'] = ('Return exactly one domain: ' + domain + '. Every clause must apply to this '
        'domain. Use BFCL JSON-only function-call output. '
        'A revision must repair the rejected mechanism, not paraphrase the same failed guidance.')
    if domain == 'bfcl':
        result['allowed_surfaces'] = [x for x in result['allowed_surfaces'] if x != 'context_update']
    from operators.harness_contract import output_contract
    result['proposal_contract'] = output_contract(result['immutable_domain_contexts'], refs)
    result['proposal_contract']['target_domains'].update(exactly_one=True, allowed=[domain])
    result['evidence_sha256'] = digest(refs)
    result['fixed3_policy_review_format_repairs'] = 1
    return result


def validate_effect(proposal, artifact):
    """Reject BFCL verification changes that cannot alter its execution path."""
    if proposal['suboperator'] != 'verification_update' or proposal['target_domains'] != ['bfcl']:
        return
    old = manager.for_domain(artifact, 'bfcl')['verification']
    change = proposal['change']
    new = {**old, **(change if isinstance(change, dict) else {'before_done': change})}
    reminder_changed = bool(old.get('before_done')) != bool(new.get('before_done'))
    old_repair = (bool(old.get('schema_check')), old.get('max_repairs', 0))
    new_repair = (bool(new.get('schema_check')), new.get('max_repairs', 0))
    repairs_changed = old_repair != new_repair and (
        old_repair[0] and old_repair[1] > 0 or new_repair[0] and new_repair[1] > 0)
    if not reminder_changed and not repairs_changed:
        raise ValueError('BFCL verification has no behavioral effect: use a changed before_done reminder '
                         'or schema_check with max_repairs 1..2; check-only settings do not change answers')


def scoped_gain_guard(verdict, baseline, outcomes, panel, target_count, domains):
    """Only tighten the original local predicate; unchanged-domain wins earn no credit."""
    if not panel or len(outcomes) != len(baseline) or len(outcomes) % len(panel):
        raise ValueError('Scoped gain requires complete paired development outcomes')
    gains = losses = pairs = 0
    for i, (old, outcome) in enumerate(zip(baseline, outcomes)):
        row = panel[i % len(panel)]
        if i % len(panel) < target_count and row['domain'] in domains:
            new = outcome['resolved']
            if type(old) is not bool or type(new) is not bool:
                raise ValueError('Scoped gain requires boolean execution results')
            pairs += 1
            gains += int(not old and new)
            losses += int(old and not new)
    return {**verdict, 'local_pass': verdict['local_pass'] and pairs > 0 and gains > losses,
            'changed_domain_guard': {'domains': sorted(domains), 'target_pairs': pairs,
                                     'gains': gains, 'regressions': losses,
                                     'passed': pairs > 0 and gains > losses}}
