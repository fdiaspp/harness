from __future__ import annotations

from pathlib import Path

import pytest

from fake_model import FakeChatModel
from harness.agent_config import load_agent_catalog
from harness.config import ConfigurationError
from harness.subagent_tools import build_subagent_tools


def _write(directory: Path, name: str, text: str) -> None:
    (directory / name).write_text(text, encoding="utf-8")


def test_loads_agents_and_resolves_subagent_names(tmp_path: Path) -> None:
    _write(tmp_path, "child.yml", "name: child\ntype: subagent\n")
    _write(tmp_path, "parent.yml", "name: parent\nsubagents: [child]\n")

    catalog = load_agent_catalog(tmp_path)

    assert catalog.get("parent").subagents == ("child",)
    assert catalog.get("child").type == "subagent"


def test_rejects_missing_subagent(tmp_path: Path) -> None:
    _write(tmp_path, "parent.yml", "name: parent\nsubagents: [missing]\n")

    with pytest.raises(ConfigurationError, match="unknown subagent"):
        load_agent_catalog(tmp_path)


def test_rejects_cycles(tmp_path: Path) -> None:
    _write(tmp_path, "a.yml", "name: a\nsubagents: [b]\n")
    _write(tmp_path, "b.yml", "name: b\nsubagents: [a]\n")

    with pytest.raises(ConfigurationError, match="cyclic"):
        load_agent_catalog(tmp_path)


def test_rejects_duplicate_names(tmp_path: Path) -> None:
    _write(tmp_path, "a.yml", "name: same\n")
    _write(tmp_path, "b.yaml", "name: same\n")

    with pytest.raises(ConfigurationError, match="duplicate"):
        load_agent_catalog(tmp_path)


def test_orchestrator_is_the_explicit_default(tmp_path: Path) -> None:
    _write(tmp_path, "zulu.yml", "name: zulu\n")
    _write(tmp_path, "orchestrator.yml", "name: orchestrator\n")

    assert load_agent_catalog(tmp_path).default.name == "orchestrator"


def test_subagent_is_exposed_as_a_delegation_tool(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "researcher.yml",
        "name: researcher\ndescription: Research task\nsystem_prompt: Research.\n",
    )
    _write(tmp_path, "orchestrator.yml", "name: orchestrator\nsubagents: [researcher]\n")
    catalog = load_agent_catalog(tmp_path)
    child_model = FakeChatModel(responses=["research result"])

    tools = build_subagent_tools(
        catalog.get("orchestrator"),
        catalog,
        model_factory=lambda _settings: child_model,
    )

    assert [tool.name for tool in tools] == ["delegate_to_researcher"]
    assert tools[0].invoke({"task": "find evidence"}) == "research result"
