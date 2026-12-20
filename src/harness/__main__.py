"""Entry point for ``python -m harness``."""

from __future__ import annotations

import sys

from harness.cli import main

if __name__ == "__main__":  # pragma: no cover - exercised through subprocess
    sys.exit(main())
