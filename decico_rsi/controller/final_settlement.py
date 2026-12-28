"""Settle the last rule revision without proposing another untested revision."""
import copy

from controller import attribution, meta_scheduler
from policy import PolicyState


def settle_final_policy(current, snapshot_doc, prior_gain, history, term_len):
    """Use confirmed selection gains; restore snapshot for a partial final term.

    System states and history are never changed. No evaluation or LLM is called.
    """
    if term_len < 1:
        raise ValueError('term_len must be positive')
    if [r.get('iteration') for r in history] != list(range(len(history))):
        raise ValueError('final settlement requires contiguous completed history')
    current = PolicyState(copy.deepcopy(current.doc))
    record = {'completed_iterations': len(history), 'term_iterations': term_len,
              'input_policy_digest': current.digest,
              'evidence': 'confirmed_selection_history_only'}
    if snapshot_doc is None:
        winner = current
        record.update(decision='keep', reason='no_pending_rule_revision')
    else:
        snapshot = PolicyState(copy.deepcopy(snapshot_doc))
        start = ((len(history) - 1) // term_len) * term_len if history else 0
        term = history[start:]
        record.update(term_iterations_observed=[r['iteration'] for r in term],
                      snapshot_digest=snapshot.digest)
        if current.digest == snapshot.digest:
            winner = current
            record.update(decision='keep', reason='no_rule_change')
        elif len(term) != term_len or prior_gain is None:
            winner = snapshot
            record.update(decision='rollback', reason='insufficient_full_term_evidence')
        else:
            winner, decision = meta_scheduler.retain_or_rollback(
                current, snapshot, attribution.term_gain(term), prior_gain)
            record.update(decision)
    record['settled_policy_digest'] = winner.digest
    return winner, record
