"""Tests for the orchestrator graph, exercised with a fake model."""

from __future__ import annotations

import sqlite3

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

from fake_model import FakeChatModel
from harness.agent import Orchestrator, build_prompt, extract_text


def _conversation() -> list[AnyMessage]:
    return [
        HumanMessage(content="first"),
        AIMessage(content="reply one"),
        HumanMessage(content="second"),
        AIMessage(content="reply two"),
        HumanMessage(content="third"),
    ]


def test_build_prompt_prepends_system_prompt() -> None:
    prompt = build_prompt([HumanMessage(content="hi")], system_prompt="be nice")

    assert isinstance(prompt[0], SystemMessage)
    assert prompt[0].content == "be nice"
    assert len(prompt) == 2


def test_build_prompt_without_system_prompt_keeps_messages() -> None:
    messages = [HumanMessage(content="hi")]

    assert build_prompt(messages) == messages


def test_build_prompt_limits_history_on_human_boundary() -> None:
    prompt = build_prompt(_conversation(), history_limit=2)

    # The window keeps the last two messages and starts at a human message.
    assert [message.content for message in prompt] == ["third"]


def test_build_prompt_unlimited_when_history_limit_is_zero() -> None:
    messages = _conversation()

    assert build_prompt(messages, history_limit=0) == messages


def test_extract_text_handles_string_and_block_content() -> None:
    assert extract_text(AIMessage(content=" hello ")) == "hello"
    assert (
        extract_text(
            AIMessage(
                content=[
                    {"type": "text", "text": "part one "},
                    {"type": "image_url", "image_url": {"url": "http://example.test"}},
                    {"type": "text", "text": "part two"},
                ]
            )
        )
        == "part one part two"
    )


def test_single_turn_returns_model_reply(fake_model: FakeChatModel) -> None:
    fake_model.responses = ["hello from the fake model"]
    orchestrator = Orchestrator(fake_model, system_prompt="system")

    assert orchestrator.send("hi") == "hello from the fake model"

    prompt = fake_model.last_prompt()
    assert isinstance(prompt[0], SystemMessage)
    assert prompt[0].content == "system"
    # The client context is a separate system message, never merged into the
    # authored prompt.
    assert isinstance(prompt[1], SystemMessage)
    assert prompt[1].content.startswith("Client context")
    assert isinstance(prompt[-1], HumanMessage)
    assert prompt[-1].content == "hi"


def test_history_accumulates_across_turns(fake_model: FakeChatModel) -> None:
    fake_model.responses = ["one", "two"]
    orchestrator = Orchestrator(fake_model)

    assert orchestrator.send("first") == "one"
    assert orchestrator.send("second") == "two"

    second_prompt = fake_model.calls[1]
    assert [
        message.content for message in second_prompt if not isinstance(message, SystemMessage)
    ] == ["first", "one", "second"]


def test_reset_starts_a_new_thread(fake_model: FakeChatModel) -> None:
    orchestrator = Orchestrator(fake_model)
    orchestrator.send("first")
    original_thread = orchestrator.thread_id

    orchestrator.reset()

    assert orchestrator.thread_id != original_thread
    orchestrator.send("fresh")
    assert [
        message.content
        for message in fake_model.last_prompt()
        if not isinstance(message, SystemMessage)
    ] == ["fresh"]


def test_checkpoints_survive_orchestrator_restart(fake_model: FakeChatModel, tmp_path) -> None:
    path = tmp_path / "checkpoints.sqlite"
    first = Orchestrator(fake_model, checkpoint_path=path)
    first.send("remember this")
    thread_id = first.thread_id
    first.close()

    fake_model.responses = ["still remembered"]
    second = Orchestrator(fake_model, checkpoint_path=path)
    second._thread_id = thread_id
    assert second.send("continue") == "still remembered"
    prompt = fake_model.last_prompt()
    assert any(
        isinstance(message, HumanMessage) and message.content == "remember this"
        for message in prompt
    )
    second.close()


def test_task_request_invokes_planner_and_executor(fake_model: FakeChatModel, tmp_path) -> None:
    fake_model.responses = [
        '[{"id":"step","description":"Do first","dependencies":[]}]',
        "step finished",
    ]
    path = tmp_path / "checkpoints.sqlite"
    orchestrator = Orchestrator(fake_model, checkpoint_path=path)
    try:
        reply = orchestrator.send("Build a feature, then test it")
        assert "completed: Do first" in reply
    finally:
        orchestrator.close()
    with sqlite3.connect(path) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
    assert {"checkpoints", "plans", "tasks"} <= tables


def test_history_limit_applies_to_conversation(fake_model: FakeChatModel) -> None:
    fake_model.responses = ["one", "two", "three"]
    orchestrator = Orchestrator(fake_model, history_limit=2)

    for text in ("first", "second", "third"):
        orchestrator.send(text)

    assert [
        message.content
        for message in fake_model.last_prompt()
        if not isinstance(message, SystemMessage)
    ] == ["third"]


def test_model_errors_propagate(fake_model: FakeChatModel) -> None:
    fake_model.fail_with = "provider exploded"
    orchestrator = Orchestrator(fake_model)

    with pytest.raises(RuntimeError, match="provider exploded"):
        orchestrator.send("hi")


def test_reset_discards_previous_messages(fake_model: FakeChatModel) -> None:
    fake_model.responses = ["one", "two"]
    orchestrator = Orchestrator(fake_model)
    orchestrator.send("first")
    orchestrator.reset()

    orchestrator.send("second")

    assert [
        message.content
        for message in fake_model.last_prompt()
        if not isinstance(message, SystemMessage)
    ] == ["second"]
