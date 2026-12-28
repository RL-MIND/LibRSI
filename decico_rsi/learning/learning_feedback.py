"""Copy a BFCL diagnostic record without altering its evaluator verdict."""


def learning_view(result):
    return {**result, 'benchmark_resolved': result.get('benchmark_resolved', result['resolved']),
            'detail': dict(result.get('detail') or {}),
            'failure_labels': list(result.get('failure_labels') or [])}
