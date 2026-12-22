import json
import time
from urllib.request import Request, urlopen

from harness.agent import Orchestrator
from harness.local_api import create_api_server


def test_local_api_uses_ephemeral_loopback_port_and_serves_turn(tmp_path, monkeypatch) -> None:
    from fake_model import FakeChatModel

    monkeypatch.chdir(tmp_path)
    agent = Orchestrator(
        FakeChatModel(responses=["Hello from Harness"]), checkpoint_path=tmp_path / "state.sqlite"
    )
    server = create_api_server(agent)
    try:
        assert server.server_address[0] == "127.0.0.1"
        assert server.server_port > 0
        import threading

        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        request = Request(
            f"http://127.0.0.1:{server.server_port}/api/turn",
            data=json.dumps({"prompt": "Hello"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            payload = json.load(response)
        assert payload["status"] == "running"
        import time

        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/state") as response:
                state = json.load(response)
            turn = next(item for item in state["turns"] if item["id"] == payload["id"])
            if turn["status"] != "running":
                break
            time.sleep(0.01)
        assert turn["status"] == "completed"
        assert turn["reply"] == "Hello from Harness"
    finally:
        server.shutdown()
        server.server_close()
        agent.close()


def test_local_api_supports_iterative_clarification_and_executes_completed_plan(tmp_path) -> None:
    from fake_model import FakeChatModel

    model = FakeChatModel(
        responses=[
            '{"questions":["Which platform?"],"tasks":[]}',
            '{"questions":["Which database?"],"tasks":[]}',
            '{"questions":[],"tasks":[{"id":"task-1","description":"Build the selected app",'
            '"dependencies":[]}]}',
            "App built",
        ]
    )
    agent = Orchestrator(model, checkpoint_path=tmp_path / "state.sqlite")
    server = create_api_server(agent)
    thread = __import__("threading").Thread(target=server.serve_forever)
    thread.start()

    def post(payload: dict[str, str]) -> dict[str, object]:
        request = Request(
            f"http://127.0.0.1:{server.server_port}/api/turn",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            return json.load(response)

    def wait_for_turn(turn_id: str, status: str) -> dict[str, object]:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/state") as response:
                state = json.load(response)
            turn = next(item for item in state["turns"] if item["id"] == turn_id)
            if turn["status"] == status:
                return turn
            time.sleep(0.01)
        raise AssertionError(f"turn did not reach {status}")

    try:
        started = post({"prompt": "Build a complete web application"})
        turn_id = str(started["id"])
        first_question = wait_for_turn(turn_id, "needs_input")
        assert first_question["question"] == "Which platform?"
        post({"turn_id": turn_id, "answer": "Web"})
        second_question = wait_for_turn(turn_id, "needs_input")
        assert second_question["question"] == "Which database?"
        post({"turn_id": turn_id, "answer": "SQLite"})
        completed = wait_for_turn(turn_id, "completed")
        assert "completed: Build the selected app — App built" in completed["reply"]
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/state") as response:
            state = json.load(response)
        assert len(state["plans"]) == 1
        assert "Web" in state["plans"][0]["request"]
        assert "SQLite" in state["plans"][0]["request"]
        assert len(model.calls) == 4
    finally:
        server.shutdown()
        server.server_close()
        agent.close()
