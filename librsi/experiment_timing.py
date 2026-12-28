"""Durable experiment wall time, shared by launchers and benchmark controllers.

Only stdlib dependencies: the observer also runs directly from a sealed runtime.
"""
import contextlib
import functools
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

POLL_SECONDS = 1.0


def experiment_root(output):
    path = Path(output).resolve()
    if path.name == 'run' and (path.parent / 'frozen-plan.json').is_file():
        return path.parent
    return path


def _directory(root):
    # Do not create the experiment directory: native controllers reserve it with
    # mkdir(exist_ok=False). The sibling journal survives even startup failures.
    return root.parent / ('.' + root.name + '.experiment-timing')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write(path, value):
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        if os.name == 'posix':
            fd = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


@contextlib.contextmanager
def _locked(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'lock').open('a+b') as stream:
        if os.name == 'posix':
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        else:
            import msvcrt
            stream.seek(0)
            stream.write(b'0')
            stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if os.name == 'posix':
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            else:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def _process(pid):
    try:
        fields = Path('/proc/' + str(pid) + '/stat').read_text().rsplit(')', 1)[1].split()
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        return {'pid': pid, 'identity': boot + ':' + fields[19],
                'ppid': int(fields[1]), 'state': fields[0]}
    except (OSError, ValueError, IndexError):
        if os.name != 'posix' and pid == os.getpid():
            return {'pid': pid, 'identity': _WINDOWS_ID, 'ppid': os.getppid(), 'state': 'R'}
        return None


_WINDOWS_ID = uuid.uuid4().hex


def _alive(owner):
    current = _process(owner['pid'])
    return current if current and current['identity'] == owner['identity'] and current['state'] not in ('Z', 'X') else None


def _related(owner):
    return _ancestor(owner, os.getpid())


def _ancestor(owner, pid):
    while pid > 1:
        current = _process(pid)
        if not current:
            break
        if current['pid'] == owner['pid'] and current['identity'] == owner['identity']:
            return True
        pid = current['ppid']
    return False


def _close_segment(ledger, at):
    if ledger['segments'] and ledger['segments'][-1]['end'] is None:
        ledger['segments'][-1]['end'] = max(at, ledger['segments'][-1]['start'])


def _sample(ledger, now):
    if now < ledger['last_observed_at']:
        raise RuntimeError('System wall clock moved backwards; timing journal was not modified')
    live = []
    for owner in ledger['owners']:
        current = _alive(owner)
        if current:
            live.append((owner, current))
    # A waiting launcher must not conceal a stopped controller. Only the deepest
    # registered participants represent current work; cleanup returns to parent.
    leaves = [(o, p) for o, p in live if not any(
        other['pid'] != o['pid'] and _ancestor(o, other['pid']) for other, _ in live)]
    running = any(p['state'] not in ('T', 't') for _, p in leaves)
    active = bool(ledger['segments'] and ledger['segments'][-1]['end'] is None)
    if running != active:
        # After an observer/host outage, never silently count the unobserved gap.
        low = ledger['last_observed_at']
        boundary = (low + now) / 2 if now - low <= 3 * POLL_SECONDS else (now if running else low)
        ledger['uncertain_boundaries'].append({'lower': low, 'upper': now,
            'estimated_at': boundary, 'reason': 'process_resumed' if running else 'process_stopped_or_lost'})
        if running:
            ledger['segments'].append({'start': boundary, 'end': None})
        else:
            _close_segment(ledger, boundary)
    ledger['owners'] = [o for o, _ in live]
    ledger['last_observed_at'] = now
    if not live:
        ledger['status'] = 'interrupted'
        if ledger['attempts'] and ledger['attempts'][-1]['ended_at'] is None:
            ledger['attempts'][-1].update(ended_at=ledger['segments'][-1]['end'], status='interrupted')
    elif not running:
        ledger['status'] = 'suspended'
    else:
        ledger['status'] = 'running'


def summarize(ledger, now=None):
    now = time.time() if now is None else now
    end = ledger.get('finished_at')
    as_of = end if end is not None else max(now, ledger['last_observed_at'])
    first = ledger['first_started_at']
    active = sum(max(0., min(s['end'] if s['end'] is not None else as_of, as_of) - s['start'])
                 for s in ledger['segments'])
    downtime = []
    cursor = first
    for segment in ledger['segments']:
        if segment['start'] > cursor:
            downtime.append({'start': cursor, 'end': segment['start']})
        cursor = segment['end'] if segment['end'] is not None else as_of
    if cursor < as_of:
        downtime.append({'start': cursor, 'end': as_of})
    uncertainty = sum(b['upper'] - b['lower'] for b in ledger['uncertain_boundaries'])
    return {'schema_version': 2, 'experiment': ledger['experiment'],
        'formula': 'end_or_as_of - first_started_at - interruption_downtime',
        'status': ledger['status'], 'first_started_at': first, 'finished_at': end,
        'as_of': as_of, 'wall_seconds': as_of - first,
        'downtime_seconds': max(0., as_of - first - active), 'effective_seconds': active,
        'effective_hours': active / 3600, 'final': end is not None,
        'attempt_count': len(ledger['attempts']), 'interruption_count': len(downtime),
        'history_complete': ledger.get('history_complete', True),
        'downtime_intervals': downtime, 'attempts': ledger['attempts'],
        'uncertain_boundaries': ledger['uncertain_boundaries'],
        'effective_seconds_bounds': [max(0., active - uncertainty), min(as_of - first, active + uncertainty)],
        'poll_seconds': POLL_SECONDS,
        'coverage': 'Invocation through cleanup; model loading, training, evaluation and live waiting included. '
                    'Graceful boundaries exact; process stops/deaths sampled; host loss bounded by last observation and restart.'}


def _save(root, ledger):
    directory = _directory(root)
    _write(directory / 'ledger.json', ledger)
    summary = summarize(ledger)
    _write(directory / 'effective-runtime.json', summary)
    if root.is_dir():
        _write(root / 'effective-runtime.json', summary)


def read_runtime(output):
    root = experiment_root(output)
    path = _directory(root) / 'ledger.json'
    if path.is_file():
        with _locked(path.parent):
            return summarize(_read(path))
    path = root / 'effective-runtime.json'
    return _read(path) if path.is_file() else None


def _observe(root, token):
    directory = _directory(root)
    while True:
        time.sleep(POLL_SECONDS)
        with _locked(directory):
            ledger = _read(directory / 'ledger.json')
            if ledger.get('observer_token') != token or not ledger['owners']:
                return
            _sample(ledger, time.time())
            _save(root, ledger)
            if not ledger['owners']:
                return


class ExperimentTimer:
    def __init__(self, output):
        self.root = experiment_root(output)
        self.token = uuid.uuid4().hex
        self.success = True

    def __enter__(self):
        directory = _directory(self.root)
        now = time.time()
        with _locked(directory):
            path = directory / 'ledger.json'
            if path.exists():
                ledger = _read(path)
                if ledger['owners']:
                    _sample(ledger, now)
                if ledger['owners'] and not any(_related(o) for o in ledger['owners']):
                    raise RuntimeError('Another experiment owns the timing journal: ' + str(self.root))
            else:
                ledger = {'schema_version': 2, 'experiment': str(self.root), 'first_started_at': now,
                    'last_observed_at': now, 'finished_at': None, 'status': 'running', 'owners': [],
                    'segments': [], 'attempts': [], 'uncertain_boundaries': []}
                ledger['history_complete'] = not any((self.root / name).exists() for name in (
                    'history.json', 'run/history.json', 'summary.json', 'events.json', 'effective-runtime.json'))
                previous = self.root / 'effective-runtime.json'
                if previous.is_file():
                    _write(directory / 'prior-effective-runtime.json', _read(previous))
            first_owner = not ledger['owners']
            if first_owner:
                ledger['attempts'].append({'started_at': now, 'ended_at': None, 'status': 'running'})
                ledger['segments'].append({'start': now, 'end': None})
                ledger['observer_token'] = uuid.uuid4().hex
                ledger['finished_at'] = None
            owner = _process(os.getpid())
            if not owner:
                raise RuntimeError('Cannot establish experiment process identity')
            ledger['owners'].append({**owner, 'token': self.token})
            ledger['last_observed_at'] = now
            ledger['status'] = 'running'
            _save(self.root, ledger)
            observer_token = ledger['observer_token']
        if first_owner:
            if os.name == 'posix':
                try:
                    self.observer = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                        '--observe', str(self.root), observer_token], stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                except BaseException:
                    self.__exit__(*sys.exc_info())
                    raise
                threading.Thread(target=self.observer.wait, daemon=True).start()
            else:
                threading.Thread(target=_observe, args=(self.root, observer_token), daemon=True).start()
        return self

    def __exit__(self, kind, value, traceback):
        with _locked(_directory(self.root)):
            ledger = _read(_directory(self.root) / 'ledger.json')
            now = time.time()
            if now < ledger['last_observed_at']:
                raise RuntimeError('System wall clock moved backwards')
            _sample(ledger, now)
            ledger['owners'] = [o for o in ledger['owners'] if o['token'] != self.token and _alive(o)]
            if not ledger['owners']:
                _close_segment(ledger, now)
                success = kind is None and self.success
                ledger['status'] = 'completed' if success else 'interrupted'
                ledger['finished_at'] = now if success else None
                ledger['attempts'][-1].update(ended_at=now, status=ledger['status'])
            ledger['last_observed_at'] = now
            _save(self.root, ledger)


def _successful(result, root):
    if isinstance(result, int) and not isinstance(result, bool) and result != 0:
        return False
    if isinstance(result, dict) and result.get('complete') is False:
        return False
    for path in (root / 'run/status.json', root / 'status.json'):
        if path.is_file() and str(_read(path).get('status', '')).upper().startswith(('PAUSED', 'ABORTED', 'FAILED')):
            return False
    return True


def timed_experiment(function):
    """Instrument public controller APIs; validation-only calls remain untimed."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        if bound.arguments.get('check', False):
            return function(*args, **kwargs)
        with ExperimentTimer(bound.arguments['output']) as timer:
            result = function(*args, **kwargs)
            timer.success = _successful(result, timer.root)
        return result
    return wrapped


def timed_campaign_main(function):
    """Cover service startup/cleanup in the single-GPU launcher entry points."""
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        argv = sys.argv[1:]
        campaign = next((v.split('=', 1)[1] for v in argv if v.startswith('--campaign=')), None)
        if campaign is None and '--campaign' in argv and argv.index('--campaign') + 1 < len(argv):
            campaign = argv[argv.index('--campaign') + 1]
        if campaign is None or '--help' in argv:
            return function(*args, **kwargs)
        with ExperimentTimer(campaign) as timer:
            result = function(*args, **kwargs)
            timer.success = _successful(result, timer.root)
        return result
    return wrapped


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] != '--observe':
        raise SystemExit('Internal experiment timing observer')
    _observe(Path(sys.argv[2]), sys.argv[3])
