"""Tests that agent tools are injected into the graph and the CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from fake_model import FakeChatModel
from harness import cli
from harness.agent import Orchestrator
from harness.agent_config import AgentCatalog, load_agent_catalog
from harness.config import Settings
from harness.tools import (
    AuditLog,
    ToolDeniedError,
    approve_all,
    build_agent_tools,
)
from harness.tools.audit import SUCCEEDED


def _tool_call(name: str, arguments: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": arguments, "id": call_id, "type": "tool_call"}],
    )


def test_orchestrator_runs_an_injected_tool(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("the answer is 42", encoding="utf-8")
    audit = AuditLog()
    tools = build_agent_tools(
        ["os.read"],
        allowed_roots=[tmp_path],
        audit=audit,
        base_dir=tmp_path,
    )
    model = FakeChatModel(
        scripted_messages=[
            _tool_call("os.read", {"path": "notes.txt"}),
            AIMessage(content="I read the file."),
        ]
    )
    orchestrator = Orchestrator(model, tools=tools)

    reply = orchestrator.send("read notes.txt")

    assert reply == "I read the file."
    assert [tool.name for tool in orchestrator.tools] == ["os.read"]
    assert len(model.calls) == 2
    tool_messages = [message for message in model.calls[1] if isinstance(message, ToolMessage)]
    assert tool_messages and "the answer is 42" in str(tool_messages[0].content)
    assert audit.events[-1].tool == "os.read"
    assert audit.events[-1].outcome == SUCCEEDED


def test_orchestrator_without_tools_keeps_single_node_behaviour(
    fake_model: FakeChatModel,
) -> None:
    fake_model.responses = ["plain"]
    orchestrator = Orchestrator(fake_model)

    assert orchestrator.tools == ()
    assert orchestrator.send("hi") == "plain"


def _catalog_with_tools(tmp_path: Path) -> AgentCatalog:
    (tmp_path / "researcher.yml").write_text(
        "name: researcher\ndescription: Research.\n", encoding="utf-8"
    )
    (tmp_path / "orchestrator.yml").write_text(
        "name: orchestrator\n"
        "subagents: [researcher]\n"
        "tools: [os.read, os.delete]\n"
        "filesystem:\n"
        "  allowed_roots: [.]\n",
        encoding="utf-8",
    )
    return load_agent_catalog(tmp_path)


def test_build_orchestrator_injects_configured_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _catalog_with_tools(tmp_path)
    model = FakeChatModel()
    monkeypatch.setattr(cli, "create_chat_model", lambda settings: model)
    audit = AuditLog()

    orchestrator = cli._build_orchestrator(
        Settings(),
        catalog.get("orchestrator"),
        catalog,
        audit=audit,
        base_dir=str(tmp_path),
    )

    assert {tool.name for tool in orchestrator.tools} == {
        "delegate_to_researcher",
        "os.read",
        "os.delete",
    }
    assert orchestrator.subagents == ("researcher",)


def test_cli_default_approval_denies_destructive_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _catalog_with_tools(tmp_path)
    target = tmp_path / "keep.txt"
    target.write_text("keep me", encoding="utf-8")
    monkeypatch.setattr(cli, "create_chat_model", lambda settings: FakeChatModel())

    orchestrator = cli._build_orchestrator(
        Settings(),
        catalog.get("orchestrator"),
        catalog,
        base_dir=str(tmp_path),
    )
    delete_tool = next(tool for tool in orchestrator.tools if tool.name == "os.delete")

    with pytest.raises(ToolDeniedError):
        delete_tool.invoke({"path": "keep.txt"})
    assert target.exists()


def test_cli_accepts_an_explicit_approver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = _catalog_with_tools(tmp_path)
    target = tmp_path / "remove.txt"
    target.write_text("bye", encoding="utf-8")
    monkeypatch.setattr(cli, "create_chat_model", lambda settings: FakeChatModel())

    orchestrator = cli._build_orchestrator(
        Settings(),
        catalog.get("orchestrator"),
        catalog,
        approval=approve_all,
        base_dir=str(tmp_path),
    )
    delete_tool = next(tool for tool in orchestrator.tools if tool.name == "os.delete")

    delete_tool.invoke({"path": "remove.txt"})
    assert not target.exists()


def test_main_executes_tools_from_the_selected_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_dir = tmp_path / "agents"
    catalog_dir.mkdir()
    (catalog_dir / "orchestrator.yml").write_text(
        "name: orchestrator\ntools: [os.read]\nfilesystem:\n  allowed_roots: [.]\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("config wired", encoding="utf-8")
    model = FakeChatModel(
        scripted_messages=[
            _tool_call("os.read", {"path": "notes.txt"}),
            AIMessage(content="done"),
        ]
    )
    monkeypatch.setattr(cli, "DEFAULT_AGENT_CONFIG_DIR", catalog_dir)
    monkeypatch.setattr(cli, "create_chat_model", lambda settings: model)
    # Agent-relative paths resolve from the process cwd; make it deterministic.
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".harness").mkdir()

    code = cli.main(["--prompt", "read the notes"])

    assert code == cli.EXIT_OK
    output = capsys.readouterr().out
    assert "Task dashboard: http://127.0.0.1:" in output
    assert output.endswith("done\n")
    tool_messages = [message for message in model.calls[1] if isinstance(message, ToolMessage)]
    assert tool_messages and "config wired" in str(tool_messages[0].content)
