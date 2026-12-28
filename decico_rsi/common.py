"""Shared audited primitives for DeciCo-RSI.

Everything that crosses a trust boundary (state, config, evidence) is hashed
with digest(); every persisted file is written atomically.
"""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from project_paths import initialize, output_path

initialize()

PROJECT = Path(__file__).resolve().parent
from modeling.student import environment_selection
_STUDENT = environment_selection()
BASE_MODEL = Path(_STUDENT['path'])
BASE_MODEL_NAME = _STUDENT['name']
AGENT_API_BASE = (os.environ.get('DECICO_RSI_API_BASE')
                  or 'http://localhost:5050/v1')


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def paired_episode_seed(row, config):
    """Shared across execution and independent identity validation."""
    material = [config['seed'], row['domain'], str(row['task_id'])]
    if config.get('_attempt') is not None:
        material.append(config['_attempt'])
    return int(digest(material)[:8], 16) % 2**31


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 23), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_text(path, value):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.tmp-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            f.write(value)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=1, ensure_ascii=False) + '\n')


def write_jsonl(path, rows):
    atomic_text(path, ''.join(canonical(row) + '\n' for row in rows))


def public_task(row):
    """Only these task fields may cross into the agent/user runtime."""
    return {'task_id': row['task_id'], 'domain': row['domain'],
            'reason_for_call': row.get('reason_for_call', '')}


def require_role(row, *allowed):
    if row.get('split_role') not in allowed:
        raise ValueError(f"split_role {row.get('split_role')!r} not in {allowed}")


def is_validation_group(group, validation_groups=None):
    """Deterministic ~10% train/validation split on the split_group hash."""
    if not isinstance(group, str) or len(group) != 64:
        raise ValueError('Learning sample must carry an audited split_group')
    if validation_groups is not None:
        return group in validation_groups
    return int(group[:8], 16) % 10 == 0
