"""Resolve the project-local state database location."""

from __future__ import annotations

import os
from pathlib import Path


def checkpoint_path(workdir: str | Path | None = None) -> Path:
    """Return the configured checkpoint path or the current workdir's default."""
    override = os.environ.get("HARNESS_CHECKPOINT_PATH")
    if override:
        return Path(override).expanduser()
    root = Path.cwd() if workdir is None else Path(workdir)
    return root / ".harness" / "checkpoints.sqlite"
