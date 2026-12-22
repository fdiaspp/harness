from __future__ import annotations

import json
import socket
import threading
import urllib.request
from urllib.error import HTTPError

import pytest

from fake_model import FakeChatModel
from harness.workflow import (
    Coordinator,
    Planner,
    TaskStore,
    create_dashboard_server,
    is_task_request,
)


def test_dashboard_uses_next_port_when_initial_port_is_occupied(tmp_path) -> None:
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]
        store = TaskStore(tmp_path / "dashboard.sqlite")
        server = create_dashboard_server(store, port=port)
        try:
            assert server.server_port == port + 1
        finally:
            server.server_close()
            store.close()


def test_dashboard_skips_consecutive_occupied_ports(tmp_path) -> None:
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", 0))
        port = first.getsockname()[1]
        second.bind(("127.0.0.1", port + 1))
        store = TaskStore(tmp_path / "dashboard.sqlite")
        server = create_dashboard_server(store, port=port)
        try:
            assert server.server_port == port + 2
        finally:
            server.server_close()
            store.close()


def test_task_request_detection() -> None:
    assert is_task_request("Build the feature, then add tests")
    assert not is_task_request("What time is it?")
    assert is_task_request("estou usando o harness e tentando planejar um projeto simples")
    assert is_task_request("Quero criar uma aplicação simples")
    assert not is_task_request("O que significa planejamento?")
    assert not is_task_request("Como explicar a relação entre Rust e SQLite?")
    assert is_task_request("cria um plano pra isso")
    assert is_task_request("Create a plan for this")


def test_store_and_coordinator_persist_dependency_execution(tmp_path) -> None:
    path = tmp_path / "workflow.sqlite"
    store = TaskStore(path)
    plan_id = store.create_plan(
        "request",
        [
            {"id": "a", "description": "First", "dependencies": []},
            {"id": "b", "description": "Second", "dependencies": ["a"]},
        ],
    )
    calls = []

    def executor(description: str, session_id: str) -> str:
        calls.append((description, session_id))
        return f"done: {description}"

    result = Coordinator(store, executor).run(plan_id)
    assert [task["status"] for task in result["tasks"]] == ["completed", "completed"]
    assert calls[0][1] != calls[1][1]
    store.close()

    reopened = TaskStore(path)
    assert reopened.get_plan(plan_id)["tasks"][1]["result"] == "done: Second"
    reopened.close()


def test_plan_rejects_cycles_and_unknown_dependencies(tmp_path) -> None:
    store = TaskStore(tmp_path / "workflow.sqlite")
    with pytest.raises(ValueError, match="cycle"):
        store.create_plan(
            "bad",
            [
                {"id": "a", "description": "A", "dependencies": ["b"]},
                {"id": "b", "description": "B", "dependencies": ["a"]},
            ],
        )
    with pytest.raises(ValueError, match="does not exist"):
        store.create_plan("bad", [{"id": "a", "description": "A", "dependencies": ["missing"]}])
    store.close()


@pytest.mark.parametrize(
    "output",
    [
        '```json\n[{"id":"task-1","description":"Write tests","dependencies":[]}]\n```',
        '{"tasks":[{"id":"task-1","description":"Ship feature","dependencies":[]}]}',
    ],
)
def test_planner_normalizes_fenced_and_structured_outputs_and_reopens(tmp_path, output) -> None:
    path = tmp_path / "planner.sqlite"
    store = TaskStore(path)
    plan_id = Planner(FakeChatModel(responses=[output]), store).plan("Build it")
    stored = store.get_plan(plan_id)
    assert stored["raw_output"] == output
    assert stored["tasks"][0]["description"] in {"Write tests", "Ship feature"}
    store.close()
    reopened = TaskStore(path)
    assert len(reopened.plans()) == 1
    assert reopened.get_plan(plan_id)["tasks"][0]["label"] == "task-1"
    reopened.close()


def test_malformed_model_output_does_not_create_plan(tmp_path) -> None:
    path = tmp_path / "planner.sqlite"
    store = TaskStore(path)
    output = "Here is a plan: {not-json}"
    with pytest.raises(ValueError):
        Planner(FakeChatModel(responses=[output]), store).plan("Build it")
    store.close()
    reopened = TaskStore(path)
    assert reopened.plans() == []
    reopened.close()


def test_model_failure_does_not_create_plan(tmp_path) -> None:
    path = tmp_path / "planner.sqlite"
    store = TaskStore(path)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        Planner(FakeChatModel(fail_with="provider unavailable"), store).plan("Build it")
    store.close()

    reopened = TaskStore(path)
    assert reopened.plans() == []
    reopened.close()


def test_planner_clarifies_repeatedly_before_persisting_tasks(tmp_path) -> None:
    store = TaskStore(tmp_path / "clarify.sqlite")
    model = FakeChatModel(
        responses=[
            '{"questions":["Which platform?"],"tasks":[]}',
            '{"questions":["Which database?"],"tasks":[]}',
            '{"questions":[],"tasks":[{"id":"task-1","description":"Build web app",'
            '"dependencies":[]}]}',
        ]
    )
    questions = []

    def answer(question: str) -> str:
        questions.append(question)
        assert store.plans() == []
        return f"Answer for {question}"

    plan_id = Planner(model, store).plan(
        "Build an app",
        clarify=answer,
    )
    assert len(questions) == 2
    plan = store.get_plan(plan_id)
    assert len(plan["tasks"]) == 1
    assert all(f"Answer for {question}" in plan["request"] for question in questions)
    assert plan["raw_output"] == model.responses[-1]
    store.close()


def test_planner_extracts_json_after_explanatory_text(tmp_path) -> None:
    path = tmp_path / "planner.sqlite"
    store = TaskStore(path)
    output = (
        "Here is the plan:\n"
        '[{"id":"task-1","description":"Create SQLite schema","dependencies":[]}]'
    )
    plan_id = Planner(FakeChatModel(responses=[output]), store).plan("Build it")
    assert store.get_plan(plan_id)["tasks"][0]["description"] == "Create SQLite schema"
    store.close()


def test_task_store_rejects_malformed_task_fields(tmp_path) -> None:
    store = TaskStore(tmp_path / "validation.sqlite")
    with pytest.raises(ValueError):
        store.create_plan("request", [{"id": [], "description": "Task"}])
    store.close()


def test_dashboard_is_read_only_and_localhost_only(tmp_path) -> None:
    store = TaskStore(tmp_path / "workflow.sqlite")
    plan_id = store.create_plan("hello", [{"id": "a", "description": "Task", "dependencies": []}])
    with pytest.raises(ValueError, match="localhost"):
        create_dashboard_server(store, host="0.0.0.0")
    server = create_dashboard_server(store, port=0)
    try:
        server_thread = threading.Thread(target=server.serve_forever)
        server_thread.start()
        url = f"http://127.0.0.1:{server.server_port}/api/plans/{plan_id}"
        with urllib.request.urlopen(url) as response:
            payload = json.load(response)
        assert payload["tasks"][0]["description"] == "Task"
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/") as response:
            page = response.read().decode()
        assert "Task dependency graph" in page
        assert "session messages" in page
        request = urllib.request.Request(url, method="POST")
        with pytest.raises(HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 405
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()
        store.close()
