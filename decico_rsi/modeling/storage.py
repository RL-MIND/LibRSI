"""Small real safetensors write/read on the final adapter filesystem."""

# Establish output containment before importing third-party runtimes.
if __name__ == '__main__':
    import sys as _sys
    _sys.dont_write_bytecode = True
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    from project_paths import initialize as _initialize_output_boundary
    _initialize_output_boundary()
    from project_paths import validate_cli_outputs as _validate_cli_outputs
    _validate_cli_outputs('--root')

import tempfile
from pathlib import Path


def verify_adapter_storage(root):
    import numpy as np
    from safetensors.numpy import save_file, load_file
    from project_paths import output_path
    root = output_path(root, label='adapter storage')
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.rsi-storage-check-', dir=root) as temp:
            path = Path(temp) / 'probe.safetensors'
            expected = np.arange(16, dtype=np.float32)
            save_file({'probe': expected}, str(path))
            if not np.array_equal(load_file(str(path))['probe'], expected):
                raise OSError('saved tensor differs from original')
        return {'status': 'passed', 'root': str(root.resolve()),
                'scope': 'small safetensors serialization and load; not disk capacity or GPU training'}
    except Exception as exc:
        raise RuntimeError('StoragePreflightError: ' + str(exc)) from exc


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    print(json.dumps(verify_adapter_storage(parser.parse_args().root)))
