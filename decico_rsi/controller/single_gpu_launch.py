"""Shared launch-time resource admission for the single-GPU entry points."""
from urllib.parse import urlsplit

from controller.service_admission import endpoint
from controller.single_gpu_scope import validate_config


def require_runtime(campaign):
    for name in ('resource_locks.py', 'single_gpu_scope.py'):
        if not (campaign / 'runtime/controller' / name).is_file():
            raise ValueError('Frozen runtime predates isolated resource leases; prepare a new campaign')


def add_port_arguments(parser):
    parser.add_argument('--student-port', type=int,
                        help='Dedicated Student port; defaults to Teacher port minus one')
    parser.add_argument('--teacher-port', type=int,
                        help='Must match data_service.api_base in the prepared config')


def ports(config, gpu, student_port=None, teacher_port=None):
    validate_config(config, gpu)
    configured = urlsplit(endpoint(config['data_service']['api_base'])).port
    teacher_port = configured if teacher_port is None else teacher_port
    student_port = teacher_port - 1 if student_port is None else student_port
    if (teacher_port != configured or student_port == teacher_port
            or not all(1024 <= p <= 65535 for p in (student_port, teacher_port))):
        raise ValueError('Use distinct unprivileged ports and the configured Teacher endpoint')
    return [('student', student_port), ('teacher', teacher_port)]
