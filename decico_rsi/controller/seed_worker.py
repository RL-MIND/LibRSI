"""Isolated evaluation process: endpoint routing never changes logical seed/config."""
import sys
from pathlib import Path
if __name__ == '__main__':
    import json
    from modeling.student import bind_environment
    bind_environment(json.loads(Path(sys.argv[1]).read_text())['config'])

from common import digest, file_sha256, read_json, write_json
from controller.call_meter import CallMeter, activate
from controller.state_assets import fingerprint
from infra import InspectionRequired


def main(path):
    path = Path(path)
    request = read_json(path)
    root = path.parent
    receipt = {'request_sha256': digest(request)}
    try:
        from modeling import client
        from evaluation.runner import evaluate
        if fingerprint(request['state']) != request['assets']:
            raise InspectionRequired('Parallel worker state assets changed')
        if request['config'].get('data_service'):
            client.configure_teacher(request['config']['data_service'])
        meter = CallMeter(root / 'calls.json', None)
        with activate(meter), meter.phase('execution'):
            result = evaluate(request['rows'], request['state'], request['config'], request['output'])
        if fingerprint(request['state']) != request['assets']:
            raise InspectionRequired('Parallel evaluation changed state assets')
        write_json(root / 'summary.json', result)
        write_json(root / 'receipt.json', {**receipt, 'status': 'complete',
                                         'result_sha256': file_sha256(root / 'summary.json')})
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        write_json(root / 'receipt.json', {**receipt, 'status': 'failed', 'error': str(exc),
            'error_type': type(exc).__name__, 'inspection_required': isinstance(exc, InspectionRequired)})
        return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
