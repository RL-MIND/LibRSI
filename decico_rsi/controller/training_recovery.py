"""One explicitly authorized, hash-bound continuation after a dead trainer."""
from pathlib import Path
from common import read_json, write_json, digest, file_sha256
from infra import InspectionRequired


def authorized_resume(output, request):
    root = Path(output)
    path = root/'training-resume.json'
    if not path.exists():
        return None
    if (root/'training-resume-dispatched.json').exists():
        raise InspectionRequired('Authorized training continuation already dispatched')
    receipt = read_json(path)
    process = root/'train-process.json'
    pointer = Path(receipt['checkpoint'])
    from controller.seed_service import alive
    if (receipt.get('version') != 1 or receipt.get('request_sha256') != digest(request)
            or receipt.get('previous_process_sha256') != file_sha256(process)
            or read_json(process).get('returncode') == 0
            or not receipt.get('previous_owner') or alive(receipt['previous_owner'])
            or pointer.parent.resolve() != (root/'training/checkpoints').resolve()
            or file_sha256(pointer) != receipt.get('checkpoint_receipt_sha256')):
        raise InspectionRequired('Training continuation evidence changed')
    checkpoint = read_json(pointer)
    filename = checkpoint['file']
    if (Path(filename).name != filename or file_sha256(pointer.parent/filename) != checkpoint['sha256']
            or checkpoint['binding'] != read_json(root/'training/checkpoint-binding.json')):
        raise InspectionRequired('Training checkpoint content or binding changed')
    return {**receipt, 'authorization_sha256': file_sha256(path),
            'process_launches': read_json(process).get('process_launches', 1) + 1}


def mark_dispatched(output, receipt):
    write_json(Path(output)/'training-resume-dispatched.json', receipt)
