#!/usr/bin/env bash
# Run on the independent machine, from the extracted verification package.
set -euo pipefail
package_dir="$(cd "$(dirname "$0")" && pwd)"
python3 "$package_dir/verify_package.py"
cd "$package_dir/source"
uv sync --frozen --group video
uv run --frozen python scripts/portfolio.py install \
  --bundle ../portfolio-v1-runtime-1.tar --target artifacts/clean-data
export FARC_DATA_DIR="$PWD/artifacts/clean-data"
export MPLBACKEND=Agg
uv run --frozen python scripts/portfolio.py verify
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen mypy
uv run --frozen --group video pytest -q -rs \
  --junitxml=artifacts/essential-tests.xml tests/test_portfolio.py -k 'not archive_points'
uv run --frozen python scripts/check_portfolio_junit.py artifacts/essential-tests.xml
uv run --frozen --group video python scripts/portfolio.py demo \
  --episode-seed 3690000 --condition persistent3 --include-contact --render \
  --out artifacts/independent-persistent
uv run --frozen --group video python scripts/portfolio.py render \
  --input artifacts/independent-persistent --out artifacts/independent-persistent.mp4
uv run --frozen --group video python scripts/portfolio.py demo \
  --episode-seed 3690000 --condition intermittent4 --include-contact --render \
  --out artifacts/independent-intermittent
uv run --frozen --group video python scripts/portfolio.py render \
  --input artifacts/independent-intermittent --out artifacts/independent-intermittent.mp4
uv run --frozen python scripts/portfolio.py evaluate --out artifacts/independent-evaluation
uv run --frozen --group video pytest -q -rs --junitxml=artifacts/full-suite.xml
# This last suite may report optional research-data skips; essential tests above must not skip.
python3 - <<'PY'
import json, platform, subprocess
from pathlib import Path
report = {'status': 'commands completed; human review and machine independence still to attest',
          'host': platform.platform(), 'architecture': platform.machine(),
          'python': platform.python_version(),
          'packages': subprocess.check_output(['uv', 'pip', 'freeze'], text=True),
          'source_state': json.loads(Path('../SOURCE_STATE.json').read_text())}
Path('artifacts/independent-machine-record.json').write_text(json.dumps(report, indent=2)+'\n')
PY
