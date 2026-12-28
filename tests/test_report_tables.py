"""Check consistency of public results without requiring the benchmark archives."""
import runpy
import unittest
from pathlib import Path


class ReportTables(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]

    def test_tables(self):
        module = runpy.run_path(str(self.root / "tools/figures.py"))
        module["verify"]()

    def test_snapshot(self):
        import hashlib
        names = {line.split("  ", 1)[1]: line[:64]
                 for line in (self.root / "SHA256SUMS").read_text(encoding="utf8").splitlines()}
        for folder in ("figures", "results"):
            for p in (self.root / "docs" / folder).iterdir():
                if p.suffix not in {".csv", ".pdf", ".png"}:
                    continue
                key = p.relative_to(self.root).as_posix()
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), names[key], key)
