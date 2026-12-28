"""Prove that auxiliary localhost services are live children of this checkout.

This checks operating-system evidence without sending a model API request.
Remote endpoints and old/copy-pasted receipts are deliberately not admitted.
"""
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

from common import file_sha256, read_json, write_json
from project_paths import PROJECT_ROOT, child_environment, output_path


def endpoint(value):
    parsed = urlsplit(value)
    if (parsed.scheme != 'http' or parsed.hostname != '127.0.0.1'
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path.rstrip('/') != '/v1' or parsed.port is None):
        raise ValueError('Project service must use an explicit 127.0.0.1 HTTP port and /v1; localhost/remote hosts are not admitted')
    return f'http://127.0.0.1:{parsed.port}/v1'


def required(config, env=None):
    env = os.environ if env is None else env
    from modeling.single_model import enabled, validate
    if enabled(config):
        validate(config)
        return []
    # rsi_loop.configure_teacher uses sealed config in preference to environment.
    teacher = config.get('data_service') or {
        'model': env.get('DECICO_RSI_DATA_MODEL') or 'Qwen3.8-27B',
        'api_base': env.get('DECICO_RSI_DATA_API_BASE') or 'http://127.0.0.1:5058/v1'}
    result = [{'role': 'teacher', 'endpoint': endpoint(teacher['api_base']),
               'model': teacher['model']}]
    simulator = config.get('user_simulator')
    # Missing simulator settings use the lane-owned Student, created by suite.
    if simulator:
        result.append({'role': 'user_simulator', 'endpoint': endpoint(simulator['api_base']),
                       'model': simulator['model'].removeprefix('openai/')})
    if any(not isinstance(row['model'], str) or not row['model'] for row in result):
        raise ValueError('Project service requires an explicit model name')
    return result


def publish(spec_path, spec, child):
    """Called only after this supervisor has actually spawned its own child."""
    from controller import seed_service
    service = spec.get('service')
    if service is None:
        return
    path = output_path(spec_path)
    write_json(path.with_suffix('.ownership.json'), {
        'schema_version': 1, 'project': str(PROJECT_ROOT),
        'supervisor': seed_service.identity(os.getpid()),
        'child': seed_service.identity(child.pid), 'spec_path': str(path),
        'spec_sha256': file_sha256(path), 'endpoint': endpoint(service['endpoint']),
        'model': service['model'], 'log': str(output_path(spec['log']))})


def _process_evidence(pid, port):
    proc = Path('/proc')/str(pid)
    fields = (proc/'stat').read_text().split(') ', 1)[1].split()
    environment = {}
    for item in (proc/'environ').read_bytes().split(b'\0'):
        key, sep, value = item.partition(b'=')
        if sep:
            environment[os.fsdecode(key)] = os.fsdecode(value)
    sockets = set()
    for row in Path('/proc/net/tcp').read_text().splitlines()[1:]:
        values = row.split()
        address, hex_port = values[1].split(':')
        if values[3] == '0A' and address == '0100007F' and int(hex_port, 16) == port:
            sockets.add('socket:['+values[9]+']')
    owned = set()
    for fd in (proc/'fd').iterdir():
        try:
            owned.add(os.readlink(fd))
        except FileNotFoundError:
            pass
    return {'parent_pid': int(fields[1]), 'cwd': (proc/'cwd').resolve(),
            'stdout': (proc/'fd/1').resolve(), 'stderr': (proc/'fd/2').resolve(),
            'environment': environment, 'listens': bool(sockets & owned),
            'command': [os.fsdecode(v) for v in (proc/'cmdline').read_bytes().split(b'\0') if v]}


def validate_contained_environment(expected, actual):
    """Independent lanes may own distinct, contained caches in this checkout.

    Require an identical output-boundary bootstrap, live ownership and contained
    paths; never equate a lane-local directory with an external destination.
    """
    for key, value in expected.items():
        observed = actual.get(key)
        if key == 'PYTHONPATH':
            if value in (observed or '').split(os.pathsep):
                continue
            reference = Path(value) / 'sitecustomize.py'
            trusted = False
            for entry in (observed or '').split(os.pathsep):
                candidate = Path(entry) / 'sitecustomize.py'
                if (entry and Path(entry).is_absolute()
                        and candidate.resolve().is_relative_to(PROJECT_ROOT)
                        and candidate.is_file() and reference.is_file()
                        and file_sha256(candidate) == file_sha256(reference)):
                    trusted = True
            if not trusted:
                raise ValueError('Owned service lacks the identical contained project output bootstrap')
        elif observed != value:
            # Non-path policy settings must still match exactly.
            if (not Path(value).is_absolute() or not isinstance(observed, str)
                    or not Path(observed).is_absolute()):
                raise ValueError('Owned service changed an output policy setting: ' + key)
            output_path(observed, label='owned contained service environment ' + key)


def validate_receipt(path, expected_sha256=None):
    from controller import seed_service
    if not sys.platform.startswith('linux'):
        raise ValueError('Project service ownership admission requires Linux /proc')
    path = output_path(path, label='service ownership receipt')
    if expected_sha256 and file_sha256(path) != expected_sha256:
        raise ValueError('Service ownership receipt changed after suite admission')
    record = read_json(path)
    if record.get('schema_version') != 1 or Path(record['project']).resolve() != PROJECT_ROOT:
        raise ValueError('Service ownership belongs to a different project')
    for item in (record['supervisor'], record['child']):
        if item.get('uid') != os.getuid() or not seed_service.alive(item):
            raise ValueError('Service ownership process is dead or has changed identity')
    spec_path = output_path(record['spec_path'], label='owned service specification')
    if file_sha256(spec_path) != record['spec_sha256']:
        raise ValueError('Owned service specification changed')
    spec = read_json(spec_path)
    address = endpoint(record['endpoint'])
    if (address != endpoint(spec['service']['endpoint']) or record['model'] != spec['service']['model']
            or output_path(record['log']) != output_path(spec['log'])):
        raise ValueError('Service ownership does not match its launch specification')
    proof = _process_evidence(record['child']['pid'], urlsplit(address).port)
    if (proof['parent_pid'] != record['supervisor']['pid'] or proof['cwd'] != PROJECT_ROOT
            or proof['command'] != spec['command'] or not proof['listens']):
        raise ValueError('Service launch, parent, project cwd, or listening socket does not match')
    log = output_path(record['log'], label='owned service log')
    if proof['stdout'] != log or proof['stderr'] != log:
        raise ValueError('Owned service stdout/stderr do not stay in the project log')
    expected = child_environment({})
    actual = proof['environment']
    validate_contained_environment(expected, actual)
    for key in ('VLLM_RPC_BASE_PATH', 'RAY_TMPDIR', 'VLLM_TORCH_PROFILER_DIR'):
        if key not in actual:
            raise ValueError('Owned service lacks contained native output setting: '+key)
        native_path = Path(actual[key])
        output_path(native_path if native_path.is_absolute() else PROJECT_ROOT/native_path, label=key)
    if actual.get('VLLM_LOGGING_CONFIG_PATH'):
        raise ValueError('Owned service inherits an unchecked native logging configuration')
    return {'path': str(path), 'sha256': file_sha256(path), 'endpoint': address,
            'model': record['model'], 'supervisor': record['supervisor'], 'child': record['child']}


def admit(configs, receipts):
    """One receipt may satisfy Teacher and simulator when both share a model."""
    checked = []
    for item in receipts:
        item = {'path': str(item)} if isinstance(item, (str, Path)) else item
        checked.append(validate_receipt(item['path'], item.get('sha256')))
    needed = [row for config in configs for row in required(config)]
    for row in needed:
        if not any(item['endpoint'] == row['endpoint'] and item['model'] == row['model']
                   for item in checked):
            raise ValueError('No live project-owned '+row['role']+' service for '
                             +row['endpoint']+' ('+row['model']+'); use --service-ownership')
    return {'status': 'admitted', 'required': needed, 'receipts': checked}
