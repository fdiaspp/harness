"""Tests for per-agent tool allowlists and filesystem roots in YAML config."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.agent_config import DEFAULT_AGENT_CONFIG_DIR, load_agent_catalog
from harness.config import ConfigurationError


def _write(directory: Path, name: str, text: str) -> None:
    (directory / name).write_text(text, encoding="utf-8")


def _agent_yaml(name: str, body: str) -> str:
    return f"name: {name}\n{body}"


def test_parses_tool_allowlist_and_filesystem_roots(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "worker.yml",
        _agent_yaml(
            "worker",
            "tools:\n  - os.read\n  - os.write\nfilesystem:\n  allowed_roots:\n    - .\n",
        ),
    )

    definition = load_agent_catalog(tmp_path).get("worker")

    assert definition.tools == ("os.read", "os.write")
    assert definition.allowed_roots == (".",)


def test_tool_allowlist_defaults_to_empty(tmp_path: Path) -> None:
    _write(tmp_path, "plain.yml", "name: plain\n")

    definition = load_agent_catalog(tmp_path).get("plain")

    assert definition.tools == ()
    assert definition.allowed_roots == ()


def test_duplicate_tool_names_are_collapsed(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "worker.yml",
        _agent_yaml(
            "worker",
            "tools: [os.read, os.read]\nfilesystem:\n  allowed_roots: [data]\n",
        ),
    )

    assert load_agent_catalog(tmp_path).get("worker").tools == ("os.read",)


def test_rejects_unknown_tool(tmp_path: Path) -> None:
    _write(tmp_path, "worker.yml", _agent_yaml("worker", "tools: [nope.read]\n"))

    with pytest.raises(ConfigurationError, match=r"unknown tool 'nope\.read'"):
        load_agent_catalog(tmp_path)


def test_rejects_non_list_tools(tmp_path: Path) -> None:
    _write(tmp_path, "worker.yml", _agent_yaml("worker", "tools: os.read\n"))

    with pytest.raises(ConfigurationError, match="tools must be a list"):
        load_agent_catalog(tmp_path)


def test_rejects_blank_tool_name(tmp_path: Path) -> None:
    _write(tmp_path, "worker.yml", _agent_yaml("worker", "tools: ['  ']\n"))

    with pytest.raises(ConfigurationError, match="tools must be a list"):
        load_agent_catalog(tmp_path)


def test_rejects_non_mapping_filesystem(tmp_path: Path) -> None:
    _write(tmp_path, "worker.yml", _agent_yaml("worker", "filesystem: [data]\n"))

    with pytest.raises(ConfigurationError, match="filesystem must be a YAML mapping"):
        load_agent_catalog(tmp_path)


def test_rejects_invalid_allowed_roots(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "worker.yml",
        _agent_yaml("worker", "filesystem:\n  allowed_roots: [1]\n"),
    )

    with pytest.raises(ConfigurationError, match=r"filesystem\.allowed_roots"):
        load_agent_catalog(tmp_path)


def test_filesystem_tools_require_allowed_roots(tmp_path: Path) -> None:
    _write(tmp_path, "worker.yml", _agent_yaml("worker", "tools: [os.read]\n"))

    with pytest.raises(ConfigurationError, match=r"require filesystem\.allowed_roots"):
        load_agent_catalog(tmp_path)


def test_default_catalog_enables_read_for_core_agents() -> None:
    """The shipped core agents can inspect files within the workspace."""

    catalog = load_agent_catalog(DEFAULT_AGENT_CONFIG_DIR)

    assert catalog.default.tools == ("os.read",)
    assert catalog.default.allowed_roots == (".",)
    assert catalog.get("researcher").tools == ("os.read",)
    assert catalog.get("researcher").allowed_roots == (".",)
