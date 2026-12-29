"""Check tracked public files, or the manifest in an exported archive. No network."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'SHA256SUMS'
CREDENTIAL = re.compile(
    rb'-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|'
    rb'\b(?:gh[pousr]_|github_pat_|sk-(?:proj-)?|hf_|xox[baprs]-)[A-Za-z0-9_-]{20,}|'
    rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|https?://[^/\s:@]+:[^\s/@]+@|'
    rb'(?i:authorization[\x22\x27 ]*[:=]\s*[\x22\x27]?bearer\s+[A-Za-z0-9_.-]{16,})'
)
PRIVATE_PATH = re.compile(rb'(?i)/(?:users|home|mnt|var/folders|private/var)/[^/\s]+/|[a-z]:\\users\\')
BLOCKED = re.compile(
    r'(?i)(?:^|/)(?:\.env[^/]*|\.runtime|ledger|outputs|checkpoints|serving-receipts|round-\d+|'
    r'toolgrad_simulator_catalog\.json|id_rsa|id_ed25519|\.netrc|\.pypirc|\.DS_Store|ISOLATION_BASELINE.json|'
    r'(?:request|response|readiness|service-lease|receipt|usage-summary|partial-trajectory)\.json|'
    r'response\.raw)(?:/|$)|\.(?:pem|p12|pfx|key|sqlite\d*|db|log|jsonl|safetensors|gguf|pt|ckpt|zip)$'
)


def inspect(name, data):
    if BLOCKED.search(name) or (name.split('/')[-1] == 'config.json'
                                and not name.startswith(('tests/', 'configs/'))):
        return 'private file or runtime output'
    if CREDENTIAL.search(data):
        return 'possible credential'
    if PRIVATE_PATH.search(data):
        return 'machine-specific path'
    if name.endswith('.html') and re.search(rb'(?i)\.zip\b|href="[^"]+\.py(?:["#])|<iframe', data):
        return 'unexpected archive or implementation link'
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='refresh checksums from tracked working files')
    parser.add_argument('--verify', action='store_true', help='verify every listed checksum and tracked path')
    args = parser.parse_args()
    manifest = ROOT / MANIFEST
    if (ROOT / '.git').exists():
        raw = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode()
        files = set(raw.split('\0')) - {'', MANIFEST}
    else:
        if args.write:
            parser.error('Regenerate only in a Git checkout')
        files = {line.split('  ', 1)[1] for line in manifest.read_text().splitlines()}
        args.verify = True
    if not files:
        raise SystemExit('No release files')
    sums = []
    errors = []
    for name in sorted(files):
        path = ROOT / name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or not path.is_file():
            errors.append(f'{name}: missing or unsafe file')
            continue
        data = path.read_bytes()
        reason = inspect(name, data)
        if reason:
            errors.append(f'{name}: {reason}')
        sums.append(f'{hashlib.sha256(data).hexdigest()}  {name}\n')
    if errors:
        raise SystemExit('\n'.join(errors))
    expected = ''.join(sums).encode()
    if args.verify and expected != manifest.read_bytes():
        raise SystemExit('Manifest and working files differ')
    if args.write:
        manifest.write_bytes(expected)
    print(f'Checked {len(files)} public files')


if __name__ == '__main__':
    main()
