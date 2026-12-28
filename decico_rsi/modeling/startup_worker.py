"""Let the ToolGrad launcher hand over the GPU after vLLM's CPU startup."""
import os
from pathlib import Path
import time

from vllm.v1.worker.gpu_worker import Worker

from common import read_json, write_json
from controller.seed_service import identity
from project_paths import output_path


class StartupWorker(Worker):
    def init_device(self):
        directory = output_path(Path(os.environ['LIBRSI_GPU_STARTUP_GATE']))
        request = identity(os.getpid())
        write_json(directory / 'gpu-request.json', request)
        grant = directory / 'gpu-grant.json'
        deadline = time.monotonic() + 1800
        while not grant.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError('Timed out waiting for the launcher GPU handoff')
            time.sleep(.05)
        if read_json(grant) != request:
            raise RuntimeError('GPU handoff belongs to a different worker')
        return super().init_device()
