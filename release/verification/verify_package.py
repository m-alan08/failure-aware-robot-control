"""Verify every handoff file before installing dependencies or loading model files."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "verification_manifest.json").read_text())
for name, expected in manifest["files"].items():
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"missing/nonregular handoff file: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"handoff SHA-256 mismatch: {name}")
print(f"PASS: {len(manifest['files'])} handoff file hashes; snapshot is not a signed attestation")
