"""Keep application outputs and dependency caches inside this physical checkout.

External models, Python environments and benchmark inputs may be read. Output
paths are resolved before use; symlink escapes and multiply-linked files fail
closed. The Python audit hook also covers direct writes/renames by dependencies.
This is a filesystem accident barrier, not a sandbox for hostile native code.
"""
import os
import hashlib
import socket
import shutil
import stat
import sys
import tempfile
from pathlib import Path


class OutputBoundaryError(ValueError):
    pass


def _find_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / 'prepare.py').is_file() and (parent / 'decico_rsi/project_paths.py').is_file():
            return parent
    raise OutputBoundaryError('Runtime must remain inside its DeciCo-RSI project checkout')


PROJECT_ROOT = _find_root()
def _local_directory(variable, default):
    path = Path(os.environ.get(variable) or default).expanduser().resolve()
    if not path.is_relative_to(PROJECT_ROOT) or path == PROJECT_ROOT:
        raise OutputBoundaryError(variable + ' must remain inside the execution checkout')
    return path


RUNTIME_ROOT = _local_directory('DECICO_RSI_RUNTIME_ROOT', PROJECT_ROOT / '.runtime')
_HOST_KEY = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:16]
RESOURCE_ROOT = _local_directory('DECICO_RSI_RESOURCE_ROOT', PROJECT_ROOT / '.runtime/resources' / _HOST_KEY)
_installed = False
_os_open = os.open


def output_path(path, *, label='output', allow_root=False, check_links=True):
    """Validate the actual destination, never only a textual prefix."""
    path = Path(path).expanduser().resolve()
    if not path.is_relative_to(PROJECT_ROOT) or (path == PROJECT_ROOT and not allow_root):
        raise OutputBoundaryError(f'{label} must be inside project {PROJECT_ROOT}: {path}')
    if check_links and path.is_file() and path.stat().st_nlink > 1:
        raise OutputBoundaryError(f'{label} is a hard-linked file; refusing mutation: {path}')
    return path


def validate_cli_outputs(*flags, argv=None):
    """Reject explicit output arguments before importing models or services.

    Normalize accepted destinations while the original cwd is still available.
    Later argument parsing and output_path checks remain authoritative, including
    for parser abbreviations. Input files are deliberately not constrained.
    """
    arguments = list(sys.argv if argv is None else argv)
    for index, argument in enumerate(arguments):
        if argument == '--':
            break
        name, separator, value = argument.partition('=')
        if name not in flags:
            continue
        if separator:
            arguments[index] = name + '=' + str(output_path(value, label=name))
        elif index + 1 < len(arguments) and not arguments[index + 1].startswith('--'):
            arguments[index + 1] = str(output_path(arguments[index + 1], label=name))
    if argv is None:
        sys.argv[:] = arguments
    return arguments


def adapter_directory():
    return output_path(os.environ.get('DECICO_RSI_ADAPTER_ROOT', PROJECT_ROOT / 'artifacts/adapters'),
                       label='DECICO_RSI_ADAPTER_ROOT')


def save_artifact_directory(path, writer):
    """Publish native-library output from a fresh project-local staging directory.

    Rust/C serializers need not emit Python's ``open`` audit event. Never give
    them a copied output tree that could contain an external symlink/hardlink.
    Existing nonempty destinations are preserved and rejected, not overwritten.
    """
    destination = output_path(path, label='native artifact directory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise OutputBoundaryError(f'Native artifact destination must be new or empty: {destination}')
    staging = Path(tempfile.mkdtemp(prefix='.artifact-', dir=destination.parent))
    try:
        writer(staging)
        for item in staging.rglob('*'):
            if item.is_symlink():
                raise OutputBoundaryError(f'Artifact serializer created a symlink: {item}')
            output_path(item, label='native artifact file')
        # Recheck after the writer; do not replace a destination populated meanwhile.
        destination = output_path(destination, label='native artifact directory')
        if destination.exists():
            if not destination.is_dir() or any(destination.iterdir()):
                raise OutputBoundaryError(f'Native artifact destination changed: {destination}')
            destination.rmdir()
        os.replace(staging, destination)
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def child_environment(base=None):
    """Override only write locations; external model/dependency paths stay readable."""
    env = dict(os.environ if base is None else base)
    env['DECICO_RSI_RUNTIME_ROOT'] = str(RUNTIME_ROOT)
    env['DECICO_RSI_RESOURCE_ROOT'] = str(RESOURCE_ROOT)
    cache = RUNTIME_ROOT / 'cache'
    locations = {
        'TMPDIR': RUNTIME_ROOT / 'tmp', 'TEMP': RUNTIME_ROOT / 'tmp', 'TMP': RUNTIME_ROOT / 'tmp',
        'XDG_CACHE_HOME': cache, 'XDG_CONFIG_HOME': RUNTIME_ROOT / 'config',
        'XDG_DATA_HOME': RUNTIME_ROOT / 'data', 'XDG_STATE_HOME': RUNTIME_ROOT / 'state',
        'XDG_RUNTIME_DIR': RUNTIME_ROOT / 'ipc',
        'HF_HOME': cache / 'huggingface', 'HF_HUB_CACHE': cache / 'huggingface/hub',
        'HUGGINGFACE_HUB_CACHE': cache / 'huggingface/hub',
        'HF_ASSETS_CACHE': cache / 'huggingface/assets', 'HF_DATASETS_CACHE': cache / 'huggingface/datasets',
        'HF_MODULES_CACHE': cache / 'huggingface/modules', 'TRANSFORMERS_CACHE': cache / 'huggingface/hub',
        'HF_XET_CACHE': cache / 'huggingface/xet',
        'TORCH_HOME': cache / 'torch', 'TORCH_EXTENSIONS_DIR': cache / 'torch/extensions',
        'TORCHINDUCTOR_CACHE_DIR': cache / 'torch/inductor', 'TRITON_CACHE_DIR': cache / 'triton',
        'CUDA_CACHE_PATH': cache / 'cuda', 'PYTORCH_KERNEL_CACHE_PATH': cache / 'torch/kernels',
        'FLASHINFER_WORKSPACE_BASE': cache / 'flashinfer-base',
        'NUMBA_CACHE_DIR': cache / 'numba', 'MPLCONFIGDIR': cache / 'matplotlib',
        'IPYTHONDIR': cache / 'ipython', 'VLLM_CACHE_ROOT': cache / 'vllm',
        'VLLM_CONFIG_ROOT': RUNTIME_ROOT / 'config/vllm',
        'PIP_CACHE_DIR': cache / 'pip',
        'TORCH_COMPILE_DEBUG_DIR': RUNTIME_ROOT / 'debug/torch-compile',
        'TRITON_DUMP_DIR': RUNTIME_ROOT / 'debug/triton',
        'WANDB_DIR': RUNTIME_ROOT / 'wandb', 'WANDB_CACHE_DIR': cache / 'wandb',
        'WANDB_CONFIG_DIR': RUNTIME_ROOT / 'config/wandb',
        'WANDB_DATA_DIR': RUNTIME_ROOT / 'wandb/data',
        'WANDB_ARTIFACT_DIR': RUNTIME_ROOT / 'wandb/artifacts',
    }
    for key, path in locations.items():
        path = output_path(path, label=key)
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    # Do not enable tracing that was disabled. If enabled by the parent shell,
    # replace its output destination before a native library can open it.
    for key, path in {
        'TORCH_TRACE': RUNTIME_ROOT / 'debug/torch-trace',
        'NCCL_DEBUG_FILE': RUNTIME_ROOT / 'debug/nccl.%h.%p.log',
        'NCCL_TOPO_DUMP_FILE': RUNTIME_ROOT / 'debug/nccl-topology.xml',
        'CUDA_COREDUMP_FILE': RUNTIME_ROOT / 'debug/cuda-core.%p',
        'PIP_LOG': RUNTIME_ROOT / 'debug/pip.log',
    }.items():
        if key in env:
            destination = output_path(path, label=key)
            destination.parent.mkdir(parents=True, exist_ok=True)
            env[key] = str(destination)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    # Also protect Python helpers that do not import common (resource hooks, -c).
    bootstrap = str(Path(__file__).resolve().parent / 'contained_python')
    entries = [bootstrap, *env.get('PYTHONPATH', '').split(os.pathsep)]
    env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(p for p in entries if p))
    return env


def configure_environment():
    os.environ.update(child_environment())
    sys.dont_write_bytecode = True
    tempfile.tempdir = os.environ['TMPDIR']


def _fd_path(fd):
    if sys.platform == 'darwin':
        import fcntl
        return os.fsdecode(fcntl.fcntl(fd, 50, bytes(1024)).split(b'\0', 1)[0])
    return os.readlink(f'/proc/self/fd/{fd}')


def _destination(path, dir_fd=None, *, check_links=True):
    if isinstance(path, int):
        if os.name != 'posix':
            return None  # File descriptors are not path redirects on Windows.
        info = os.fstat(path)
        if not stat.S_ISREG(info.st_mode) and not stat.S_ISDIR(info.st_mode):
            return None  # Pipes, sockets and devices are process/GPU I/O, not output files.
        if check_links and stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise OutputBoundaryError(f'Output descriptor {path} refers to a hard-linked file')
        path = _fd_path(path)
    path = Path(os.fsdecode(path))
    if dir_fd not in (None, -1) and not path.is_absolute():
        if os.name != 'posix':
            raise OutputBoundaryError('Unsupported relative directory descriptor')
        path = Path(_fd_path(dir_fd)) / path
    # GPU and null devices are not experiment artifact destinations.
    if path.exists() and stat.S_ISCHR(path.stat().st_mode):
        return None
    return output_path(path, allow_root=True, check_links=check_links)


def _audit(event, args):
    if event == 'open':
        path, mode, flags = args
        if (flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND) or (
                isinstance(mode, str) and any(c in mode for c in 'wax+')):
            _destination(path)
    elif event in ('os.remove', 'os.rmdir'):
        _destination(args[0], args[1], check_links=False)
    elif event in ('os.mkdir', 'os.chmod', 'os.chown'):
        _destination(args[0], args[-1])
    elif event == 'os.utime':
        _destination(args[0], args[-1])
    elif event == 'os.truncate':
        _destination(args[0])
    elif event == 'os.rename':
        _destination(args[0], args[2], check_links=False)
        _destination(args[1], args[3], check_links=False)
    elif event == 'os.link':
        _destination(args[0], args[2], check_links=False)
        _destination(args[1], args[3], check_links=False)
    elif event == 'os.symlink':
        destination = _destination(args[1], args[2])
        target = Path(os.fsdecode(args[0]))
        _destination(target if target.is_absolute() else destination.parent / target)
    elif event == 'mmap.__new__':
        # mmap does not open the file again. A descriptor inherited from the
        # caller can otherwise bypass the open audit hook. ACCESS_READ and
        # ACCESS_COPY never modify the backing file; anonymous mappings are
        # process memory, not output files.
        import mmap
        fd, _length, access, _offset = args
        if fd >= 0 and access not in (mmap.ACCESS_READ, mmap.ACCESS_COPY):
            if access == mmap.ACCESS_DEFAULT and os.name == 'posix':
                import fcntl
                if fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY:
                    return
            _destination(fd)


def _guard_descriptor_writes():
    """Guard APIs that write an existing fd without emitting an open event.

    This preserves pipes/sockets used by subprocesses and CUDA. It also leaves
    input descriptors readable: only the destination of a copy is checked.
    """
    import functools
    for name, index, keyword in (
            ('write', 0, 'fd'), ('writev', 0, 'fd'), ('pwrite', 0, 'fd'),
            ('pwritev', 0, 'fd'), ('sendfile', 0, 'out_fd'),
            ('copy_file_range', 1, 'dst'), ('splice', 1, 'dst')):
        original = getattr(os, name, None)
        if original is None:
            continue
        def guarded(*args, _original=original, _index=index, _keyword=keyword, **kwargs):
            descriptor = args[_index] if len(args) > _index else kwargs.get(_keyword)
            if descriptor is not None:
                _destination(descriptor)
            return _original(*args, **kwargs)
        setattr(os, name, functools.wraps(original)(guarded))


def initialize():
    """Call before importing third-party runtimes or opening logs in a command-line process."""
    global _installed
    configure_environment()
    adapter_directory()  # Reject a stale external adapter override before starting work.
    if not _installed:
        # CPython's open audit event omits dir_fd; resolve it before dispatch.
        def checked_open(path, flags, mode=0o777, *, dir_fd=None):
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                _destination(path, dir_fd)
                if dir_fd not in (None, -1) and not os.path.isabs(path):
                    # Give the subsequent audit event the same directory context.
                    path = Path(_fd_path(dir_fd)) / os.fsdecode(path)
                    dir_fd = None
            return _os_open(path, flags, mode, dir_fd=dir_fd)
        os.open = checked_open
        if _os_open in os.supports_dir_fd:
            os.supports_dir_fd.add(checked_open)
        _guard_descriptor_writes()
        sys.addaudithook(_audit)
        _installed = True
