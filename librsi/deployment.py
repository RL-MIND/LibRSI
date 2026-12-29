"""Optional cross-checkout isolation and inherited GPU lease verification."""
import json
import os
from pathlib import Path
import socket
import hashlib


def protected_runner_alive(base):
    status=Path(base)/'runner-status.json'
    if not status.exists():return False
    row=json.loads(status.read_text())
    if row.get('status')!='running':return False
    pid=row.get('runner_pid')
    if type(pid) is not int or pid<1:raise ValueError('Invalid protected runner identity')
    try:return str(Path(base)/'runner.py').encode() in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:return False
    except PermissionError as exc:raise RuntimeError('Cannot verify protected experiment') from exc


def identity_alive(value):
    try:
        p=Path('/proc')/str(value['pid'])
        fields=(p/'stat').read_text().split(') ',1)[1].split()
        return fields[0]!='Z' and fields[19]==str(value['start']) and p.stat().st_uid==value['uid']
    except (OSError,KeyError,TypeError):return False


def concurrent_receipt(root, baseline):
    path=os.environ.get('LIBRSI_CONCURRENT_RECEIPT')
    if not path:return None
    path=Path(path).resolve()
    if not path.is_relative_to(root.resolve()):raise RuntimeError('Concurrent receipt escapes checkout')
    doc=json.loads(path.read_text())
    roles = (baseline.get('inference_gpu'), baseline.get('training_gpu'))
    if any(type(g) is not int or g < 0 for g in roles) or len(set(roles)) != 2:
        raise RuntimeError('Isolation baseline must declare distinct inference and training GPUs')
    if (doc.get('project')!=str(root.resolve()) or doc.get('protected_project')!=baseline['active_project']
            or not identity_alive(doc.get('guardian',{})) or doc.get('host')!=socket.gethostname()
            or (doc.get('inference_gpu'),doc.get('training_gpu'))!=roles):
        raise RuntimeError('Invalid or expired concurrent deployment receipt')
    hostkey=hashlib.sha256(socket.gethostname().encode()).hexdigest()[:16]
    locks=Path(baseline['active_project'])/'.runtime/resources'/hostkey/'parallel-gpu-leases'
    entries={int(e['gpu']):e for e in doc.get('leases',[])}
    if set(entries)!=set(roles) or len(doc['leases'])!=2:raise RuntimeError('Both shared GPU leases are required')
    # Bind each proof to the guardian's exact open descriptor. PCACHE/FUSE
    # mounts can report a different st_dev from the kernel /proc/locks key;
    # fdinfo proves ownership without equating those two device namespaces.
    guardian = Path('/proc') / str(doc['guardian']['pid'])
    for gpu, e in entries.items():
        p = locks / f'gpu-{gpu}.lock'
        stat = p.stat()
        if str(p) != e['path'] or stat.st_ino != e['inode'] or stat.st_dev != e['device']:
            raise RuntimeError('GPU lease file identity changed')
        verified = False
        for fd in (guardian / 'fd').iterdir():
            try:
                if fd.resolve() != p.resolve():
                    continue
                opened = fd.stat()
                if (opened.st_dev, opened.st_ino) != (stat.st_dev, stat.st_ino):
                    continue
                lines = (guardian / 'fdinfo' / fd.name).read_text().splitlines()
            except FileNotFoundError:
                continue  # The guardian may close an unrelated descriptor.
            for line in lines:
                fields = line.split()
                if (len(fields) >= 9 and fields[0] == 'lock:'
                        and fields[2] == 'FLOCK' and fields[4] == 'WRITE'
                        and fields[5] == str(doc['guardian']['pid'])
                        and fields[6].rsplit(':', 1)[-1] == str(stat.st_ino)
                        and fields[7:9] == ['0', 'EOF']):
                    verified = True
        if not verified:
            raise RuntimeError('Guardian does not own the protected project GPU lease')
    return doc


def assert_execution_allowed(root=None):
    if root is None:
        from project_paths import PROJECT_ROOT
        root=PROJECT_ROOT
    root=Path(root)
    path=root/'ISOLATION_BASELINE.json'
    if not path.exists():return None
    baseline=json.loads(path.read_text())
    receipt=concurrent_receipt(root,baseline)
    if protected_runner_alive(Path(baseline['active_campaign']).parent) and receipt is None:
        raise RuntimeError('Protected experiment is still active; execution requires verified concurrent GPU leases. No GPU/service/model request was started.')
    return receipt


def assert_gpu_allowed(gpu,purpose):
    receipt=assert_execution_allowed()
    if receipt is not None and int(gpu)!=receipt[purpose+'_gpu']:
        raise RuntimeError('GPU is not assigned to this concurrent role')
    return receipt


def shared_lease_fds():
    """Pass original lease descriptions through every supervised GPU process."""
    raw=os.environ.get('LIBRSI_SHARED_GPU_FDS','')
    if not raw:return ()
    receipt=json.loads(Path(os.environ['LIBRSI_CONCURRENT_RECEIPT']).read_text())
    expected={(v['device'],v['inode']) for v in receipt['leases']}
    descriptors=tuple(int(v) for v in raw.split(','))
    actual={(os.fstat(fd).st_dev,os.fstat(fd).st_ino) for fd in descriptors}
    if actual!=expected:raise RuntimeError('Inherited shared GPU lease descriptors changed')
    return descriptors
