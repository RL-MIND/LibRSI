"""Frozen official WebShop goals, source assets and outcome-blind partitions.

The official baseline indexes the shuffled human-goal list: test 0:500,
eval 500:1500, train 1500:. We retain those identities and exclude overlapping
product/instruction groups from the less protected split. The catalog is shared,
as in WebShop; the instruction/target groups, not catalog products, are held out.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import random
import re
import shutil
import subprocess

from . import SOURCE_COMMIT, SOURCE_REPOSITORY, VERSION
from .io import contained, digest, read, sha256, write

ROLES = ('improve', 'selection', 'audit', 'sealed_test')
PARTITION_POLICY = 'official-human-test500-eval1000-train-group-selection-v1'
SOURCE_MANIFEST = '.librsi-webshop-source.json'
SOURCE_VERSION = 'librsi-webshop-source-v1'
PRODUCTS = 'data/items_shuffle.json'
ATTRIBUTES = 'data/items_ins_v2.json'
HUMAN_GOALS = 'data/items_human_ins.json'
INDEX = 'search_engine/indexes'
_VERIFIED_FILES = {}
_GOAL_IDENTITIES = {}


def _source_paths(root):
    package = contained(root, 'web_agent_site')
    return sorted(p.relative_to(root).as_posix() for p in package.rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')


def _asset_paths(root):
    index = contained(root, INDEX)
    if not index.is_dir():
        raise ValueError('Missing full-catalog WebShop Lucene index: ' + str(index))
    paths = [PRODUCTS, ATTRIBUTES, HUMAN_GOALS]
    paths += sorted(p.relative_to(root).as_posix() for p in index.rglob('*') if p.is_file())
    if len(paths) == 3:
        raise ValueError('WebShop Lucene index is empty')
    for rel in paths:
        if not contained(root, rel).is_file():
            raise ValueError('Missing WebShop source asset: ' + rel)
    return paths


def _inspect_checkout(root):
    def git(*args):
        proc = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
        if proc.returncode:
            raise ValueError('WebShop source must be a checkout of the pinned official commit: ' + proc.stderr.strip())
        return proc.stdout.strip()
    if git('rev-parse', 'HEAD') != SOURCE_COMMIT:
        raise ValueError('WebShop source commit differs from ' + SOURCE_COMMIT)
    if git('status', '--porcelain', '--untracked-files=all', '--', 'web_agent_site'):
        raise ValueError('Official WebShop source has local changes; use an unchanged checkout')
    paths = _source_paths(root)
    if 'web_agent_site/envs/web_agent_text_env.py' not in paths:
        raise ValueError('Official WebShop text engine is missing')
    return paths


def prepare_source(data_root, *, env_python=None, seed=233):
    """Prepare once with the official engine, without model calls or downloads.

    data_root is the complete official checkout with full data and Lucene index.
    The engine runs in an isolated interpreter; subsequent partition reads do not
    import it. The hidden goals stay in the source binding, never in task rows.
    """
    root = Path(data_root).resolve()
    target = root / SOURCE_MANIFEST
    if target.exists():
        verify_source(root)
        return read(target)
    source_paths = _inspect_checkout(root)
    asset_paths = _asset_paths(root)
    files = {rel: sha256(contained(root, rel)) for rel in source_paths + asset_paths}
    from .env import WorkerEnvironment
    env = WorkerEnvironment(python=env_python, log_dir=root / '.librsi-webshop-prepare', timeout=1800)
    try:
        exported = env.prepare(data_root=root, seed=seed)
    finally:
        env.close()
    goals = exported['goals']
    if len(goals) <= 1500:
        raise ValueError('Official full-catalog human-goal splits require more than 1500 goals')
    snapshot = {'version': SOURCE_VERSION, 'source_repository': SOURCE_REPOSITORY,
                'source_commit': SOURCE_COMMIT, 'construction_seed': seed,
                'observation_mode': 'text_rich', 'human_goals': True, 'num_products': None,
                'source_paths': source_paths, 'asset_paths': asset_paths, 'files': files,
                'products_path': PRODUCTS, 'attributes_path': ATTRIBUTES,
                'human_goals_path': HUMAN_GOALS, 'index_path': INDEX,
                'goals': goals, 'goals_sha256': digest(goals),
                'product_prices_sha256': exported['product_prices_sha256'],
                'runtime_versions': exported['versions'], 'model_calls': 0}
    # Detect concurrent source/data changes while the native engine was loading.
    _validate_source(snapshot)
    _verify_files(root, snapshot)
    write(target, snapshot)
    return snapshot


def _validate_source(source):
    if (source.get('version') != SOURCE_VERSION or source.get('source_commit') != SOURCE_COMMIT
            or source.get('source_repository') != SOURCE_REPOSITORY
            or source.get('human_goals') is not True or source.get('num_products') is not None
            or source.get('observation_mode') != 'text_rich'):
        raise ValueError('Unknown WebShop source contract')
    if (source.get('products_path'), source.get('attributes_path'), source.get('human_goals_path'),
            source.get('index_path')) != (PRODUCTS, ATTRIBUTES, HUMAN_GOALS, INDEX):
        raise ValueError('WebShop source must bind the official full-catalog assets')
    if type(source.get('construction_seed')) is not int:
        raise ValueError('Invalid WebShop construction seed')
    goals = source.get('goals')
    if not isinstance(goals, list) or len(goals) <= 1500 or digest(goals) != source.get('goals_sha256'):
        raise ValueError('WebShop frozen goal list changed or is incomplete')
    for goal in goals:
        if not all(isinstance(goal.get(k), str) and goal[k].strip()
                   for k in ('asin', 'category', 'instruction_text')):
            raise ValueError('Invalid official WebShop goal')
    declared = source.get('source_paths', []) + source.get('asset_paths', [])
    if not declared or len(set(declared)) != len(declared) or set(source.get('files', {})) != set(declared):
        raise ValueError('Invalid WebShop source file inventory')
    if not source.get('runtime_versions') or not re.fullmatch('[0-9a-f]{64}', source.get('product_prices_sha256', '')):
        raise ValueError('Missing WebShop runtime/price binding')


def _verify_files(root, source):
    if _source_paths(root) != source['source_paths'] or _asset_paths(root) != source['asset_paths']:
        raise ValueError('WebShop source file inventory changed')
    key = (str(root), digest(source['files']))
    # First use hashes every byte. Subsequent resets still stat every bound
    # file; size/mtime/ctime/inode changes trigger full verification again.
    signature = []
    for rel in source['files']:
        stat = contained(root, rel).stat()
        signature.append((rel, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
    if _VERIFIED_FILES.get(key) == signature:
        return
    for rel, expected in source['files'].items():
        if sha256(contained(root, rel)) != expected:
            raise ValueError('WebShop source asset changed: ' + rel)
    if len(_VERIFIED_FILES) >= 8:
        _VERIFIED_FILES.clear()
    _VERIFIED_FILES[key] = signature


def verify_source(data_root, *, manifest_path=SOURCE_MANIFEST, expected_sha256=None, verify_files=True):
    root = Path(data_root).resolve()
    path = contained(root, manifest_path)
    if expected_sha256 is not None and sha256(path) != expected_sha256:
        raise ValueError('WebShop source manifest changed')
    source = read(path)
    _validate_source(source)
    if verify_files:
        _verify_files(root, source)
    return source


def _original_split(index):
    return 'test' if index < 500 else 'eval' if index < 1500 else 'train'


def _goal_groups(goals):
    # Transitive connected components protect both target-product paraphrases
    # and exact instruction duplicates associated with different products.
    parent = list(range(len(goals)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i, goal in enumerate(goals):
        text = re.sub(r', and price lower than [\d.]+ dollars\s*$', '', goal['instruction_text'].casefold())
        for key in (('asin', goal['asin'].casefold()), ('instruction', ' '.join(text.split()))):
            if key in owners:
                parent[find(i)] = find(owners[key])
            else:
                owners[key] = i
    groups = defaultdict(list)
    for i in range(len(goals)):
        groups[find(i)].append(i)
    return {digest(sorted(digest(goals[i]) for i in indices)): indices for indices in groups.values()}


def _goal_identities(source):
    key = source['goals_sha256']
    if key not in _GOAL_IDENTITIES:
        identities = {}
        for group, indices in _goal_groups(source['goals']).items():
            retained = min((_original_split(i) for i in indices), key={'test': 0, 'eval': 1, 'train': 2}.get)
            category = min(source['goals'][i]['category'] for i in indices)
            for index in indices:
                identities[index] = (group, category, retained)
        if len(_GOAL_IDENTITIES) >= 8:
            _GOAL_IDENTITIES.clear()
        _GOAL_IDENTITIES[key] = identities
    return _GOAL_IDENTITIES[key]


AUDIT_POLICY = 'official-human-test500-eval1000-train-group-selection-audit-cap-v2'


def _limit_audit(parts, excluded, size, seed):
    if type(size) is not int or size < 1 or size > len(parts['audit']):
        raise ValueError('Audit size must be a positive integer within the available pool')
    categories = sorted({r['category'] for r in parts['audit']})
    keep = set()
    for index, category in enumerate(categories):
        target = size // len(categories) + (index < size % len(categories))
        groups = defaultdict(list)
        for row in parts['audit']:
            if row['category'] == category:
                groups[row['split_group']].append(row)
        # Exact-size subset sum over complete groups, ranked independently of outcomes.
        reachable = {0: ()}
        for group in sorted(groups, key=lambda g: digest([seed, 'audit-cap-v2', category, g])):
            n = len(groups[group])
            for total, chosen in sorted(list(reachable.items()), reverse=True):
                if total + n <= target and total + n not in reachable:
                    reachable[total + n] = chosen + (group,)
            if target in reachable:
                break
        if target not in reachable:
            raise ValueError('Cannot meet stratified Audit size with complete groups: ' + category)
        keep.update(reachable[target])
    removed = [r for r in parts['audit'] if r['split_group'] not in keep]
    parts['audit'] = [r for r in parts['audit'] if r['split_group'] in keep]
    excluded.extend({'goal_index': r['goal_index'], 'original_split': 'eval',
                     'split_group': r['split_group'], 'retained_official_split': 'eval',
                     'reason': 'audit_size_limit'} for r in removed)


def _partition_rows(source, source_sha, seed, selection_per_type, audit_size=None):
    goals = source['goals']
    parts = {role: [] for role in ROLES}
    train = defaultdict(list)
    excluded = []
    priority = {'test': 0, 'eval': 1, 'train': 2}
    for group, indices in sorted(_goal_groups(goals).items()):
        retained = min((_original_split(i) for i in indices), key=priority.get)
        members = []
        # A component can link category variants; a canonical category keeps it
        # intact for stratification and does not reveal reward target details.
        category = min(str(goals[i]['category']) for i in indices)
        for index in indices:
            original = _original_split(index)
            if original != retained:
                excluded.append({'goal_index': index, 'original_split': original,
                                 'split_group': group, 'retained_official_split': retained,
                                 'reason': 'target_or_instruction_group_crosses_official_split'})
                continue
            members.append({'domain': 'webshop', 'benchmark': 'webshop',
                'task_id': f'webshop-{index:05d}-' + digest(goals[index])[:16],
                'category': category, 'original_category': goals[index]['category'],
                'original_split': original, 'split_group': group,
                'goal_index': index, 'goal_sha256': digest(goals[index]),
                'source_manifest_path': SOURCE_MANIFEST, 'source_manifest_sha256': source_sha})
        if retained == 'train':
            train[category].append(members)
        else:
            role = 'sealed_test' if retained == 'test' else 'audit'
            parts[role].extend({**row, 'split_role': role} for row in members)
    rng = random.Random(seed)
    for category, groups in sorted(train.items()):
        if len(groups) <= selection_per_type:
            raise ValueError('Insufficient independent train groups for category: ' + category)
        rng.shuffle(groups)
        for i, members in enumerate(groups):
            role = 'selection' if i < selection_per_type else 'improve'
            parts[role].extend({**row, 'split_role': role} for row in members)
    if audit_size is not None:
        _limit_audit(parts, excluded, audit_size, seed)
    for rows in parts.values():
        rows.sort(key=lambda row: row['task_id'])
    if any(not rows for rows in parts.values()):
        raise ValueError('Every WebShop partition role must be nonempty')
    return parts, sorted(excluded, key=lambda row: row['goal_index'])


def build(data_root, output, *, seed=42, selection_per_type=30, env_python=None, audit_size=None):
    """Freeze Improve/Selection/Audit/Sealed-test; never evaluate during splitting."""
    output = Path(output)
    if output.exists():
        raise ValueError('Partition output must be new')
    if type(selection_per_type) is not int or selection_per_type < 1 or type(seed) is not int:
        raise ValueError('Selection group count must be positive and seed must be an integer')
    source = prepare_source(data_root, env_python=env_python)
    source_path = Path(data_root) / SOURCE_MANIFEST
    source_sha = sha256(source_path)
    parts, excluded = _partition_rows(source, source_sha, seed, selection_per_type, audit_size)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source_path, output / 'source.json')
    for role, rows in parts.items():
        (output / (role + '.jsonl')).write_text(
            ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n' for row in rows),
            encoding='utf-8', newline='\n')
    write(output / 'excluded.json', excluded)
    manifest = {'version': VERSION, 'partition_policy': PARTITION_POLICY, 'domains': ['webshop'],
        'seed': seed, 'selection_groups_per_type': selection_per_type,
        'source_root_at_preparation': str(Path(data_root).resolve()),
        'source_repository': SOURCE_REPOSITORY, 'source_commit': SOURCE_COMMIT,
        'source_manifest_sha256': source_sha, 'source_goals_sha256': source['goals_sha256'],
        'original_split_ranges': {'test': [0, 500], 'eval': [500, 1500], 'train': [1500, len(source['goals'])]},
        'counts': {role: len(rows) for role, rows in parts.items()},
        'group_counts': {role: len({row['split_group'] for row in rows}) for role, rows in parts.items()},
        'category_counts': {role: dict(Counter(row['category'] for row in rows)) for role, rows in parts.items()},
        'sha256': {role + '.jsonl': sha256(output / (role + '.jsonl')) for role in ROLES},
        'excluded_sha256': sha256(output / 'excluded.json'), 'model_calls': 0}
    if audit_size is not None:
        manifest.update(partition_policy=AUDIT_POLICY, audit_size=audit_size)
    manifest['excluded_counts'] = dict(Counter(row['reason'] for row in excluded))
    manifest['excluded_original_split_counts'] = dict(Counter(row['original_split'] for row in excluded))
    write(output / 'manifest.json', manifest)
    return manifest


def load(partition, role):
    if role not in ROLES:
        raise ValueError('Unknown WebShop role; use the single Selection role')
    root = Path(partition)
    manifest = read(root / 'manifest.json')
    if manifest.get('version') != VERSION or manifest.get('partition_policy') not in (PARTITION_POLICY, AUDIT_POLICY):
        raise ValueError('Unknown WebShop partition contract')
    if (root / 'meta_eval.jsonl').exists():
        raise ValueError('Single-Selection partition contains a stale Meta-eval file')
    if set(manifest.get('sha256', {})) != {r + '.jsonl' for r in ROLES}:
        raise ValueError('Partition roles differ from declared protocol')
    source_path = root / 'source.json'
    if sha256(source_path) != manifest.get('source_manifest_sha256'):
        raise ValueError('Partition source binding changed')
    source = read(source_path)
    _validate_source(source)
    if (manifest.get('domains') != ['webshop'] or manifest.get('source_commit') != SOURCE_COMMIT
            or manifest.get('source_repository') != SOURCE_REPOSITORY
            or manifest.get('source_goals_sha256') != source['goals_sha256']
            or manifest.get('original_split_ranges') != {'test': [0, 500], 'eval': [500, 1500], 'train': [1500, len(source['goals'])]}):
        raise ValueError('Partition source provenance changed')
    if (type(manifest.get('seed')) is not int or type(manifest.get('selection_groups_per_type')) is not int
            or manifest['selection_groups_per_type'] < 1):
        raise ValueError('Invalid partition seed/Selection group count')
    capped = manifest['partition_policy'] == AUDIT_POLICY
    if capped != ('audit_size' in manifest) or (capped and (type(manifest['audit_size']) is not int or manifest['audit_size'] < 1)):
        raise ValueError('Invalid Audit size binding')
    expected, exclusions = _partition_rows(source, sha256(source_path), manifest['seed'], manifest['selection_groups_per_type'], manifest.get('audit_size'))
    if sha256(root / 'excluded.json') != manifest.get('excluded_sha256') or read(root / 'excluded.json') != exclusions:
        raise ValueError('Partition exclusion record changed')
    if (manifest.get('excluded_counts') != dict(Counter(row['reason'] for row in exclusions))
            or manifest.get('excluded_original_split_counts') != dict(Counter(row['original_split'] for row in exclusions))):
        raise ValueError('Partition exclusion counts disagree with contents')
    parts = {}
    for name in ROLES:
        path = root / (name + '.jsonl')
        if sha256(path) != manifest['sha256'][path.name]:
            raise ValueError('Partition content changed')
        parts[name] = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if parts[name] != expected[name]:
            raise ValueError('Partition task identity, source split or group assignment changed')
    for key, actual in (
        ('counts', {r: len(rows) for r, rows in parts.items()}),
        ('group_counts', {r: len({row['split_group'] for row in rows}) for r, rows in parts.items()}),
        ('category_counts', {r: dict(Counter(row['category'] for row in rows)) for r, rows in parts.items()})):
        if manifest.get(key) != actual:
            raise ValueError('Partition counts disagree with contents')
    return parts[role], manifest


def verify_game(row, data_root, *, verify_files=True):
    """Verify exact goal identity and native assets; compatible with text evaluators."""
    source = verify_source(data_root, manifest_path=row['source_manifest_path'],
                           expected_sha256=row['source_manifest_sha256'], verify_files=verify_files)
    index = row.get('goal_index')
    if type(index) is not int or not 0 <= index < len(source['goals']):
        raise ValueError('Invalid WebShop goal index')
    goal = source['goals'][index]
    group, category, retained = _goal_identities(source)[index]
    if (digest(goal) != row.get('goal_sha256') or row.get('original_split') != _original_split(index)
            or row.get('task_id') != f'webshop-{index:05d}-' + digest(goal)[:16]
            or row.get('domain') != 'webshop' or row.get('benchmark') != 'webshop'
            or row.get('split_group') != group or row.get('category') != category
            or row.get('original_category') != goal['category'] or retained != _original_split(index)):
        raise ValueError('WebShop task identity changed')
    expected_split = {'improve': 'train', 'selection': 'train', 'audit': 'eval', 'sealed_test': 'test'}
    if expected_split.get(row.get('split_role')) != row['original_split']:
        raise ValueError('WebShop task role disagrees with official split')
    return contained(data_root, row['source_manifest_path'])


verify_task = verify_game


def subset(rows, per_type=None):
    if per_type is None:
        return rows
    if type(per_type) is not int or per_type < 1:
        raise ValueError('per_type must be positive')
    groups = defaultdict(list)
    for row in rows:
        groups[row['category']].append(row)
    selected = []
    for category in sorted(groups):
        keys = sorted({row['split_group'] for row in groups[category]})[:per_type]
        selected.extend(row for row in groups[category] if row['split_group'] in keys)
    return selected
