"""Improve-only, deterministic BFCL mismatch symptoms, never a causal diagnosis.

The scorer remains authoritative. Minimum-cost call alignment explains failures;
it does not change scores. Receipts contain indices/paths, not reference answers.
"""
from collections import Counter

from common import digest
from benchmarks.scoring import equal, matches

VERSION = 'bfcl-observed-mismatch-v2-official'
FAILURE_TYPES = (
    'bfcl_response_format', 'bfcl_wrong_function',
    'bfcl_missing_required_argument', 'bfcl_argument_type', 'bfcl_argument_value',
    'bfcl_extra_argument', 'bfcl_missing_call', 'bfcl_extra_call', 'bfcl_call_order',
    'bfcl_multiturn_state', 'bfcl_multiturn_response', 'bfcl_multiturn_clarification',
    'bfcl_multiturn_unavailable_tool', 'bfcl_multiturn_step_limit',
)


def _issue(label, path=(), reason=None):
    return {'label': label, 'argument_path': list(path), 'reason': reason}


def _schema(value, spec, path=()):
    kind = spec.get('type')
    valid = {'string': lambda: type(value) is str, 'integer': lambda: type(value) is int,
        'number': lambda: type(value) in (int, float), 'boolean': lambda: type(value) is bool,
        'array': lambda: type(value) is list, 'object': lambda: type(value) is dict,
        'null': lambda: value is None}
    if kind is not None and (kind not in valid or not valid[kind]()):
        return [_issue('bfcl_argument_type', path, 'schema_type_mismatch')]
    issues = []
    if 'enum' in spec and not any(equal(value, item) for item in spec['enum']):
        issues.append(_issue('bfcl_argument_value', path, 'outside_schema_enum'))
    if kind == 'object':
        props = spec.get('properties', {})
        for key in sorted(set(spec.get('required', [])) - value.keys()):
            issues.append(_issue('bfcl_missing_required_argument', (*path, key), 'schema_required'))
        for key, item in value.items():
            if key in props:
                issues.extend(_schema(item, props[key], (*path, key)))
            elif spec.get('additionalProperties') is False:
                issues.append(_issue('bfcl_extra_argument', (*path, key), 'schema_disallows_argument'))
    if kind == 'array' and isinstance(spec.get('items'), dict):
        for index, item in enumerate(value):
            issues.extend(_schema(item, spec['items'], (*path, index)))
    return issues


def _exact(actual, expected, path, blocked):
    # Type/missing/schema errors already explain this path; do not double-count
    # the same mismatch as a value error. Sibling errors remain independent.
    if any(tuple(path[:len(p)]) == p for p in blocked) or equal(actual, expected):
        return []
    if isinstance(actual, dict) and isinstance(expected, dict):
        result = []
        for key in sorted(actual.keys() - expected.keys()):
            if (*path, key) not in blocked:
                result.append(_issue('bfcl_extra_argument', (*path, key), 'not_in_requested_arguments'))
        for key in sorted(expected.keys() - actual.keys()):
            if (*path, key) not in blocked:
                result.append(_issue('bfcl_argument_value', (*path, key), 'requested_optional_argument_absent'))
        for key in sorted(actual.keys() & expected.keys()):
            result.extend(_exact(actual[key], expected[key], (*path, key), blocked))
        return result
    if isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
        return [issue for i, (a, e) in enumerate(zip(actual, expected))
                for issue in _exact(a, e, (*path, i), blocked)]
    return [_issue('bfcl_argument_value', path, 'reference_mismatch')]


def _pair(row, prediction, expected):
    if prediction['name'] != expected['name']:
        return [_issue('bfcl_wrong_function', reason='function_identity_mismatch')]
    if row.get('bfcl_scoring'):
        from benchmarks.bfcl_official import pair_matches
        if pair_matches(row, prediction, expected):
            return []
    spec = next(t['function']['parameters'] for t in row['tools']
                if t['function']['name'] == expected['name'])
    actual, reference = prediction['arguments'], expected['arguments']
    issues = _schema(actual, spec)
    blocked = {tuple(i['argument_path']) for i in issues}
    if row['answer_kind'] == 'exact':
        issues.extend(_exact(actual, reference, (), blocked))
    else:
        required = set(spec.get('required', []))
        for key in sorted(actual.keys() - reference.keys()):
            if (key,) not in blocked:
                issues.append(_issue('bfcl_extra_argument', (key,), 'not_in_requested_arguments'))
        for key, choices in reference.items():
            if any(p and p[0] == key or not p for p in blocked):
                continue
            if key in actual:
                if not any(equal(actual[key], value) for value in choices):
                    issues.append(_issue('bfcl_argument_value', (key,), 'no_allowed_reference_value'))
            elif key in required:
                # Already covered by schema_required for valid imported rows.
                issues.append(_issue('bfcl_missing_required_argument', (key,), 'schema_required'))
            elif '' not in choices:
                issues.append(_issue('bfcl_argument_value', (key,), 'requested_optional_argument_absent'))
    unique = {digest(issue): issue for issue in issues}
    return list(unique.values())


def _assignment(cost):
    """Deterministic Hungarian assignment, O(n^3), with no new dependency."""
    n = len(cost)
    u, v, owner, way = [0]*(n+1), [0]*(n+1), [0]*(n+1), [0]*(n+1)
    for row in range(1, n+1):
        owner[0] = row
        column, minimum, used = 0, [float('inf')]*(n+1), [False]*(n+1)
        while True:
            used[column] = True
            active = owner[column]
            delta, next_column = float('inf'), 0
            for j in range(1, n+1):
                if used[j]: continue
                reduced = cost[active-1][j-1] - u[active] - v[j]
                if reduced < minimum[j]: minimum[j], way[j] = reduced, column
                if minimum[j] < delta: delta, next_column = minimum[j], j
            for j in range(n+1):
                if used[j]: u[owner[j]] += delta; v[j] -= delta
                else: minimum[j] -= delta
            column = next_column
            if owner[column] == 0: break
        while column:
            previous = way[column]
            owner[column] = owner[previous]
            column = previous
    return sorted((owner[j]-1, j-1) for j in range(1, n+1))


def diagnose(row, prediction, *, parse_error=None):
    if row.get('domain') != 'bfcl' or row.get('split_role') != 'improve':
        raise ValueError('BFCL learning diagnosis requires an improve task')
    expected = row['expected_calls']
    issues, alignment = [], []
    if parse_error is not None:
        issues = [_issue('bfcl_response_format', reason='response_not_parseable')]
    elif not matches(row, prediction):
        n, m = len(prediction), len(expected)
        size = max(n, m)
        pairs = {(i,j): _pair(row,p,e) for i,p in enumerate(prediction) for j,e in enumerate(expected)}
        maximum = max((len(value) for value in pairs.values()), default=0)
        function_weight = size * (maximum + 1) + 1
        exact_weight = size * (function_weight + maximum + 1) + 1
        # First preserve every possible exact match, then same-function matches,
        # then minimize parameter symptoms. Dummy pair count is fixed by n-m.
        costs = [[(exact_weight * bool(pairs[i,j]) + function_weight *
                    (prediction[i]['name'] != expected[j]['name']) + len(pairs[i,j]))
                  if i < n and j < m else exact_weight + function_weight
                  for j in range(size)] for i in range(size)]
        for i, j in _assignment(costs):
            if i >= n:
                issues.append({**_issue('bfcl_missing_call', reason='unmatched_required_call'), 'reference_index': j})
            elif j >= m:
                issues.append({**_issue('bfcl_extra_call', reason='unmatched_predicted_call'), 'prediction_index': i})
            else:
                alignment.append({'prediction_index': i, 'reference_index': j})
                issues.extend({**issue, 'prediction_index': i} for issue in pairs[i,j])
        if (not row['unordered'] and n == m and all(not pairs[i,j] for i,j in
                ((a['prediction_index'], a['reference_index']) for a in alignment))
                and any(a['prediction_index'] != a['reference_index'] for a in alignment)):
            issues.append(_issue('bfcl_call_order', reason='ordered_call_alignment_differs'))
        if not issues:
            issues = [_issue('unresolved_task', reason='unclassified_matcher_rejection')]
    counts = dict(Counter(issue['label'] for issue in issues))
    labels = [label for label in (*FAILURE_TYPES, 'unresolved_task') if label in counts]
    return {'version': VERSION, 'split_role': 'improve', 'task_sha256': digest(row),
        'labels': labels, 'counts': counts, 'issues': issues, 'alignment': alignment,
        'prediction_count': None if parse_error is not None else len(prediction),
        'expected_count': len(expected), 'semantics': 'observed_mismatches_not_proven_causes'}
