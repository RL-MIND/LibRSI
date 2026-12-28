"""Hash-bound completed task evidence, reusable within one evaluation request.

Normal negative task results are cached too: recovery must not select a better
sample by rerunning failures. Legacy outcomes are never discovered implicitly;
an explicitly audited migration may register them with commit().
"""
from pathlib import Path
import threading

from common import digest, file_sha256, paired_episode_seed, read_json, write_json
from infra import InspectionRequired


class TaskRecords:
    def __init__(self, root, identity, rows, state, config):
        self.root = Path(root).resolve()
        self.path = self.root / 'evaluation-tasks.json'
        self.identity, self.state, self.config = identity, state, config
        self.lock = threading.RLock()
        self.rows = {self.key(row): row for row in rows}
        if len(self.rows) != len(rows):
            raise InspectionRequired('Duplicate evaluation task identities')
        self.doc = read_json(self.path) if self.path.exists() else {
            'schema_version': 1, 'request_sha256': identity, 'tasks': {}}
        if self.doc.get('schema_version') != 1 or self.doc.get('request_sha256') != identity:
            raise InspectionRequired('Evaluation task cache request changed')
        if set(self.doc['tasks']) - set(self.rows):
            raise InspectionRequired('Unexpected cached evaluation tasks')
        self.results = {}
        # Validate all reusable evidence before dispatching any missing task.
        for key, entry in self.doc['tasks'].items():
            if entry['row_sha256'] != digest(self.rows[key]):
                raise InspectionRequired('Cached evaluation row changed')
            for relative, expected in entry['evidence_sha256'].items():
                path = self._path(relative)
                if not path.is_file() or file_sha256(path) != expected:
                    raise InspectionRequired('Cached task evidence changed: ' + str(path))
            outcome = self._path(entry['outcome'])
            if entry['outcome'] not in entry['evidence_sha256']:
                raise InspectionRequired('Cached task outcome is not hash-bound')
            result = read_json(outcome)
            self._validate(self.rows[key], result, outcome)
            self.results[key] = result

    @staticmethod
    def key(row):
        return digest([row['domain'], str(row['task_id'])])

    def _path(self, relative):
        raw = Path(relative)
        path = (self.root / raw).resolve()
        if raw.is_absolute() or '..' in raw.parts or not path.is_relative_to(self.root / 'evaluation-attempts'):
            raise InspectionRequired('Task evidence path leaves evaluation attempts')
        return path

    def _validate(self, row, result, outcome):
        if (str(result.get('task_id')) != str(row['task_id'])
                or result.get('domain') != row['domain']
                or result.get('seed') != paired_episode_seed(row, self.config)
                or result.get('execution_model') != self.state['model']
                or result.get('execution_backend', 'student') != self.config.get('_execution_backend', 'student')
                or type(result.get('resolved')) is not bool
                or result.get('error') or result.get('execution_status') == 'not_started'
                or Path(result.get('episode_dir', '')).resolve() != outcome.parent):
            raise InspectionRequired('Cached task execution identity is invalid')

    def get(self, row):
        return self.results.get(self.key(row))

    def commit(self, row, result, *, persist=True):
        if result.get('error') or result.get('execution_status') == 'not_started':
            return False
        with self.lock:
            key = self.key(row)
            if key not in self.rows or self.rows[key] != row:
                raise InspectionRequired('Cannot cache an undeclared evaluation task')
            if key in self.results:
                if self.results[key] != result:
                    raise InspectionRequired('Cannot replace a completed task outcome')
                return True
            outcome = Path(result['episode_dir']).resolve() / 'outcome.json'
            try:
                relative = str(outcome.relative_to(self.root))
            except ValueError as exc:
                raise InspectionRequired('Task outcome outside evaluation root') from exc
            self._path(relative)
            self._validate(row, result, outcome)
            if not outcome.is_file() or read_json(outcome) != result:
                raise InspectionRequired('Returned task result differs from persisted outcome')
            paths = list(outcome.parent.rglob('*'))
            if any(p.is_symlink() for p in paths):
                raise InspectionRequired('Task evidence contains a symlink')
            evidence = {str(p.relative_to(self.root)): file_sha256(p) for p in paths if p.is_file()}
            self.doc['tasks'][key] = {'row_sha256': digest(row), 'outcome': relative,
                                     'evidence_sha256': evidence}
            if persist:
                write_json(self.path, self.doc)
            self.results[key] = result
            return True

    def evidence(self):
        return {name: checksum for entry in self.doc['tasks'].values()
                for name, checksum in entry['evidence_sha256'].items()}
