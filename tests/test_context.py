"""Tests for the fresh client context injected into every model call."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool

from fake_model import FakeChatModel
from harness import agent as agent_module
from harness import subagent_tools as subagent_module
from harness.agent import Orchestrator, build_prompt
from harness.agent_config import load_agent_catalog
from harness.context import build_client_context, resolve_username
from harness.subagent_tools import build_subagent_tools

EXPECTED_HEADER = "Client context (generated for this request):"


def _fixed_context() -> str:
    return build_client_context(
        workdir="/tmp/workspace",
        now=datetime(2026, 12, 20, 2, 25, 31, tzinfo=UTC),
        environ={"USER": "felipe"},
    )


def test_build_client_context_includes_workdir_time_and_username() -> None:
    assert _fixed_context() == (
        f"{EXPECTED_HEADER}\n"
        "- Current working directory: /tmp/workspace\n"
        "- Current UTC time: 2026-12-20T02:25:31Z\n"
        "- Username: felipe"
    )


def test_username_prefers_user_over_username() -> None:
    assert resolve_username({"USER": "primary", "USERNAME": "secondary"}) == "primary"


def test_username_falls_back_to_username() -> None:
    assert resolve_username({"USERNAME": "fallback"}) == "fallback"


def test_username_is_omitted_when_unavailable() -> None:
    context = build_client_context(
        workdir="/tmp/workspace",
        now=datetime(2026, 12, 20, tzinfo=UTC),
        environ={"USER": "   ", "USERNAME": ""},
    )

    assert "Username:" not in context
    assert resolve_username({}) is None


def test_timestamp_is_converted_to_utc() -> None:
    context = build_client_context(
        workdir="/tmp/workspace",
        now=datetime(2026, 12, 20, 4, 25, 31, tzinfo=timezone(timedelta(hours=2))),
        environ={"USER": "felipe"},
    )

    assert "- Current UTC time: 2026-12-20T02:25:31Z" in context


def test_workdir_defaults_to_the_process_working_directory(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    context = build_client_context(
        now=datetime(2026, 12, 20, tzinfo=UTC),
        environ={"USER": "tester"},
    )

    assert f"- Current working directory: {os.getcwd()}" in context


def test_build_prompt_places_context_after_the_system_prompt() -> None:
    prompt = build_prompt(
        [HumanMessage(content="hi")],
        system_prompt="be nice",
        context="ctx",
    )

    assert [type(message) for message in prompt] == [
        SystemMessage,
        SystemMessage,
        HumanMessage,
    ]
    assert [message.content for message in prompt] == ["be nice", "ctx", "hi"]


def test_build_prompt_without_context_keeps_previous_behaviour() -> None:
    prompt = build_prompt([HumanMessage(content="hi")], system_prompt="be nice")

    assert [message.content for message in prompt] == ["be nice", "hi"]


def _ping_tool() -> StructuredTool:
    def ping() -> str:
        return "pong"

    return StructuredTool.from_function(func=ping, name="ping", description="Ping.")


def test_orchestrator_refreshes_context_for_every_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts = iter(["context-1", "context-2", "context-3"])
    monkeypatch.setattr(agent_module, "build_client_context", lambda: next(contexts))
    model = FakeChatModel(
        scripted_messages=[
            AIMessage(
                content="",
                tool_calls=[{"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"}],
            ),
            AIMessage(content="done"),
        ],
        responses=["second reply"],
    )
    orchestrator = Orchestrator(model, system_prompt="system", tools=[_ping_tool()])

    orchestrator.send("first")
    orchestrator.send("second")

    # The tool loop invokes the model twice within a single turn; each call gets
    # its own freshly generated context.
    assert [
        message.content for message in model.calls[0] if isinstance(message, SystemMessage)
    ] == ["system", "context-1"]
    assert [
        message.content for message in model.calls[1] if isinstance(message, SystemMessage)
    ] == ["system", "context-2"]
    assert [
        message.content for message in model.calls[2] if isinstance(message, SystemMessage)
    ] == ["system", "context-3"]


def test_orchestrator_does_not_persist_context_in_graph_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts = iter(["context-1", "context-2", "context-3"])
    monkeypatch.setattr(agent_module, "build_client_context", lambda: next(contexts))
    model = FakeChatModel(
        scripted_messages=[
            AIMessage(
                content="",
                tool_calls=[{"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"}],
            ),
            AIMessage(content="done"),
        ],
        responses=["second reply"],
    )
    orchestrator = Orchestrator(model, tools=[_ping_tool()])

    orchestrator.send("first")
    orchestrator.send("second")

    # Contexts only travel in prompts: the history sent on the second turn holds
    # the two prior turns' messages and the new human message, with exactly one
    # context system message.
    second_turn = model.calls[2]
    context_messages = [
        message
        for message in second_turn
        if isinstance(message, SystemMessage) and "context-" in str(message.content)
    ]
    assert len(context_messages) == 1
    assert context_messages[0].content == "context-3"
    history_text = " ".join(
        str(message.content) for message in second_turn if not isinstance(message, SystemMessage)
    )
    assert "context-1" not in history_text
    assert "context-2" not in history_text


def test_subagent_receives_its_own_prompt_and_a_fresh_context(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "researcher.yml").write_text(
        "name: researcher\ndescription: Research task\nsystem_prompt: Research.\n",
        encoding="utf-8",
    )
    (tmp_path / "orchestrator.yml").write_text(
        "name: orchestrator\nsubagents: [researcher]\n", encoding="utf-8"
    )
    catalog = load_agent_catalog(tmp_path)
    child_model = FakeChatModel(responses=["one", "two"])
    contexts = iter(["child-context-1", "child-context-2"])
    monkeypatch.setattr(subagent_module, "build_client_context", lambda: next(contexts))

    tools = build_subagent_tools(
        catalog.get("orchestrator"),
        catalog,
        model_factory=lambda _settings: child_model,
    )
    tool = tools[0]

    assert tool.invoke({"task": "find evidence"}) == "one"
    assert tool.invoke({"task": "find more"}) == "two"

    assert [message.content for message in child_model.calls[0]] == [
        "Research.",
        "child-context-1",
        "find evidence",
    ]
    assert [message.content for message in child_model.calls[1]] == [
        "Research.",
        "child-context-2",
        "find more",
    ]
    assert all(isinstance(message, SystemMessage) for message in child_model.calls[0][:2])
