"""Source-checkout entry point for the portfolio application."""

import sys
from pathlib import Path

# Source-checkout entry point also works when editable .pth processing is unavailable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from farc.portfolio.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
