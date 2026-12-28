"""Harness attempt ledger: the institutional memory of what was tried.

Every harness round — accepted, rejected, or invalid — appends one entry.
The ledger is what the next derivation reads (错误归因 + 已有尝试记录 ⇒ 下次
改进方向), so a rejected hypothesis is never blindly re-proposed and a
surface that keeps failing visibly accumulates its track record.

Entries: {iteration, suboperator, hypothesis, failure_targets,
          change_excerpt, outcome}
outcome is one of:
  {'accepted': True,  'gains': g, 'regressions': r, 'p': p}
  {'accepted': False, 'gains': g, 'regressions': r, 'p': p}
  {'invalid': reason}
"""
import difflib
import json

MAX_HYPOTHESIS_CHARS = 300
MAX_CHANGE_EXCERPT_CHARS = 800


def _norm(text):
    return ' '.join(str(text).lower().split())


def record(attempts, iteration, suboperator, proposal, failure_targets,
           outcome):
    entry = {
        'iteration': iteration,
        'suboperator': suboperator,
        'hypothesis': str((proposal or {}).get('hypothesis') or ''
                          )[:MAX_HYPOTHESIS_CHARS],
        'failure_targets': list(failure_targets or []),
        'target_domains': list((proposal or {}).get('target_domains') or []),
        'change_excerpt': _norm((proposal or {}).get('change'))
        [:MAX_CHANGE_EXCERPT_CHARS],
        'outcome': outcome,
    }
    attempts.append(entry)
    return entry


def summarize_for_prompt(attempts, max_items=12):
    """Compact ledger view for the derivation/proposal prompts."""
    view = []
    for a in attempts[-max_items:]:
        outcome = a.get('outcome') or {}
        if 'invalid' in outcome:
            verdict = f"invalid ({str(outcome['invalid'])[:80]})"
        elif outcome.get('accepted'):
            verdict = (f"ACCEPTED (gains {outcome.get('gains')}, "
                       f"regressions {outcome.get('regressions')}, "
                       f"p={outcome.get('p')})")
        else:
            verdict = (f"rejected (gains {outcome.get('gains')}, "
                       f"regressions {outcome.get('regressions')}, "
                       f"p={outcome.get('p')})")
        if outcome.get('evidence_scope') == 'inner_improve':
            verdict = 'LOCAL ONLY; production not accepted: ' + verdict
        view.append({'iteration': a.get('iteration'),
                     'evidence_scope': outcome.get('evidence_scope', 'legacy_or_outer'),
                     'suboperator': a.get('suboperator'),
                     'targeted': a.get('failure_targets'),
                     'target_domains': a.get('target_domains', []),
                     'hypothesis': a.get('hypothesis'),
                     'change_excerpt': a.get('change_excerpt'),
                     'rejection_feedback': json.dumps(
                         outcome.get('rejection_feedback'), ensure_ascii=False)[:3000]
                         if outcome.get('rejection_feedback') else None,
                     'verdict': verdict})
    return view


def rejection_count(attempts, suboperator, failure_target):
    """How often (surface, target) was already tried and NOT accepted."""
    count = 0
    for a in attempts:
        if a.get('suboperator') != suboperator:
            continue
        if failure_target and failure_target not in (a.get('failure_targets')
                                                     or []):
            continue
        outcome = a.get('outcome') or {}
        if not outcome.get('accepted'):
            count += 1
    return count


def is_near_duplicate(attempts, suboperator, change_text, threshold=0.85):
    """True when the proposed change text is near-identical to a previously
    rejected/invalid attempt on the same surface. Prevents 're-roll the dice
    until the gate lets it through'."""
    candidate = _norm(change_text)
    if not candidate:
        return False
    for a in attempts:
        if a.get('suboperator') != suboperator:
            continue
        outcome = a.get('outcome') or {}
        if outcome.get('accepted'):
            continue
        previous = a.get('change_excerpt') or ''
        if not previous:
            continue
        ratio = difflib.SequenceMatcher(None, candidate, previous).ratio()
        if ratio > threshold:
            return True
    return False
