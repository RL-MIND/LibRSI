"""Idempotent model-decision stages: request changes are errors, interrupted
decisions are not blindly regenerated, rejections are not replayed."""
from pathlib import Path
from infra import InspectionRequired

from common import digest, file_sha256, read_json, write_json


class StageIntegrityError(InspectionRequired):
    pass


class IncompleteStageError(InspectionRequired):
    pass


def run_once(directory, request, compute):
    """compute() runs only if this exact request never completed here before."""
    directory = Path(directory)
    request_path = directory / 'request.json'
    result_path = directory / 'result.json'
    request_digest = digest(request)
    if result_path.exists():
        record = read_json(request_path)
        if record['sha256'] != request_digest:
            raise StageIntegrityError(f'stage request changed: {directory}')
        if record.get('result_sha256') != file_sha256(result_path):
            raise StageIntegrityError(f'stage result changed or not committed: {directory}')
        return read_json(result_path)
    if request_path.exists():
        record = read_json(request_path)
        if record['sha256'] != request_digest:
            raise StageIntegrityError(f'stage request changed: {directory}')
        # Interrupted with IDENTICAL inputs: recompute. An LLM analysis stage
        # has no side effects, and recomputation is the only way a watchdog
        # restart can make progress after a mid-iteration crash. A changed
        # request still refuses loudly.
        request_path.unlink()
    write_json(request_path, {'sha256': request_digest, 'request': request})
    result = compute()
    write_json(result_path, result)
    write_json(request_path, {'sha256': request_digest, 'request': request,
                              'result_sha256': file_sha256(result_path)})
    return result
