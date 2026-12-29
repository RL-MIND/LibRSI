"""Public release boundaries and compatibility checks."""
from pathlib import Path
import json
import hashlib
import os
import tempfile
from unittest.mock import patch
import runpy
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
inspect = runpy.run_path(str(ROOT/'tools/check_release.py'))['inspect']


class Distribution(unittest.TestCase):
    def test_runtime_and_secrets(self):
        for path in ('job/ledger/a', 'job/config.json', 'job/requests/1/receipt.json',
                     'job/round-1/state', '.env.local', 'weights.pt', 'run/sign.key'):
            self.assertTrue(inspect(path, b''), path)
        for data in (b'ghp_' + b'a'*30, b'/home' + b'/example/model'):
            self.assertTrue(inspect('sample.py', data))
        self.assertIsNone(inspect('configs/default.yaml', b'http://127.0.0.1:8000'))

    def test_examples(self):
        from librsi.config import load
        for path in (ROOT/'configs').glob('*.yaml'):
            with self.subTest(path=path.name):
                load(path)
        subprocess.run([sys.executable, '-c',
                        "import sys; sys.path.insert(0, 'decico_rsi'); "
                        "from benchmarks.bfcl_profile import validate; "
                        "from librsi.config import load; validate(load('configs/decico.yaml'))"],
                       cwd=ROOT, check=True)

    def test_html(self):
        for path in (ROOT/'docs').glob('*.html'):
            self.assertIsNone(inspect(path.name, path.read_bytes()))
        text = (ROOT/'docs/index.html').read_text()
        self.assertEqual(text.count('LingDT Team, Ant Digital Technologies, Ant Group'), 2)

    def test_catalog_requires_exact_file(self):
        from librsi.operators.toolgrad_simulator_catalog import environments
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, 'path', [str(ROOT/'decico_rsi'), *sys.path]):
            catalog = Path(tmp)/'catalog.json'
            with patch.dict(os.environ, LIBRSI_TOOLGRAD_CATALOG=str(catalog)):
                with self.assertRaises(FileNotFoundError):
                    environments()
                catalog.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'catalog changed'):
                    environments()

    def test_gpu_lanes_bound_to_spec(self):
        with patch.object(sys, 'path', [str(ROOT/'decico_rsi'), *sys.path]):
            from modeling.elastic_gpu_pool import settings, InspectionRequired
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'lanes.json'
            spec = dict(version=1, primary_gpu=0, spares=[1], context=128,
                        endpoints={'0':'http://127.0.0.1:8000', '1':'http://127.0.0.1:8001'},
                        model='fixture', model_path='weights')
            pool = dict(version=1, spec=str(path), registry=str(ROOT/'.runtime/registry'),
                        locks=str(ROOT/'.runtime/locks'))
            cfg = dict(workers=2, inference_mode='student_only', elastic_gpu_pool=pool,
                       student=dict(name='fixture', path='weights'),
                       parallel_evaluation=dict(enabled=False),
                       serving_requirements=dict(student=dict(max_model_len=128)))

            def bind(**changes):
                path.write_text(json.dumps({**spec, **changes}))
                pool['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()

            bind()
            self.assertEqual(settings(cfg)[1], spec)
            path.write_text('{}')
            with self.assertRaises(InspectionRequired):
                settings(cfg)
            for change in (dict(spares=[0]), dict(spares=[-1]), dict(endpoints={}),
                           dict(endpoints={'0':'same','1':'same'}), dict(model='other')):
                bind(**change)
                with self.assertRaises(ValueError):
                    settings(cfg)
