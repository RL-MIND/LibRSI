"""Content identity of active state assets, independent of their directory names."""
from pathlib import Path
from common import file_sha256


def _file(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('State assets cannot be symlinks')
    return file_sha256(path)


def _tree(path):
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        raise ValueError('Missing or symlinked state asset directory')
    if any(p.is_symlink() for p in path.rglob('*')):
        raise ValueError('State assets cannot contain symlinks')
    return {str(p.relative_to(path)): _file(p) for p in sorted(path.rglob('*')) if p.is_file()}


def fingerprint(state, working_pool=None, registry=None):
    snapshot = Path(state['data_path']).parent / 'snapshot-manifest.json' if state.get('data_path') else None
    extra = {}
    if snapshot is not None and snapshot.is_file():
        from learning.snapshot import verify
        verify(state['data_path'], snapshot)
        extra['accepted_snapshot'] = _file(snapshot)
    return {**extra, 'harness': _tree(state['harness']),
            'adapter': _tree(state['adapter_path']) if state.get('adapter_path') else None,
            'accepted_pool': _file(state['data_path']) if state.get('data_path') else None,
            'working_pool': _file(working_pool) if working_pool else None,
            'registry': _file(registry) if registry and Path(registry).is_file() else None}
