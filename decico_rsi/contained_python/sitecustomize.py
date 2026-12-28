"""Inherited Python startup guard for Nested-RSI child processes."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from project_paths import initialize
    initialize()
except BaseException as exc:
    # Python normally swallows sitecustomize exceptions. A child must fail closed.
    print(f'Nested-RSI output containment failed: {exc}', file=sys.stderr, flush=True)
    os._exit(78)
