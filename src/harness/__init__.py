"""Minimal LangGraph CLI harness.

The package exposes a single generic orchestrator agent wrapped in a LangGraph
``StateGraph`` and a small interactive command line front end.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:  # pragma: no cover - trivial packaging fallback
    __version__ = version("harness")
except PackageNotFoundError:  # pragma: no cover - only when running from a source tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
