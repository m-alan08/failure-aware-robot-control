# Praneeth: one-command verification on a different machine

This command is prepared only; it was not sent to or run by Praneeth. Give him the existing **runtime-complete authorized-review package**, not the source-only public candidate. Do not place that runtime/media package on a new public host while permissions remain unresolved. His machine needs Python 3, uv, network access to locked dependencies and a working graphics backend. Python 3.12 is selected by the package. For a supported headless Linux setup, set MUJOCO_GL=egl; on macOS use a normal terminal with graphics access.

Copy the package to his machine, then paste this single command, replacing only its final path. It verifies the exact package hash, extracts into a fresh temporary directory and executes the existing driver. No training or tuning occurs. No output is uploaded automatically.

```bash
bash -c 'set -euo pipefail; pkg="$1"; work="$(mktemp -d)"; python3 - "$pkg" "$work" <<"PY"
import hashlib, pathlib, sys, tarfile
p=pathlib.Path(sys.argv[1])
expected="2a4b5a12aca19793c115a5255b3af90c091fc50de983e4b62c218bd25765e606"
assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, "package checksum mismatch"
with tarfile.open(p) as archive:
    members=archive.getmembers()
    assert all(m.isfile() and not m.name.startswith("/") and ".." not in pathlib.Path(m.name).parts for m in members)
    archive.extractall(sys.argv[2])
PY
cd "$work"; python3 verify_package.py; bash verify.sh; printf "Verification evidence directory: %s\n" "$work/source/artifacts"' _ /path/to/portfolio-v1-independent-verification.tar.gz
```

Expected mandatory result: 35 essential tests, zero skipped/failed/error, exact runtime hashes and per-episode reference parity. The final full suite can explicitly skip optional historical-raw checks; report them. Return the machine/OS/CPU, JUnit, generated independent-machine record, numerical evaluation outputs and demo decode records. Do not claim independent reproduction before it occurs. This package is a reviewed uncommitted source snapshot; final release verification must identify the approved commit too.
