import json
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
