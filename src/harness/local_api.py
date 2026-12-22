"""Loopback-only JSON API for the OpenTUI client."""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from harness.agent import Orchestrator
from harness.logging_setup import redact
from harness.workflow import TaskStore

logger = logging.getLogger(__name__)
MAX_BODY = 64 * 1024


def create_api_server(orchestrator: Orchestrator, *, port: int = 0) -> ThreadingHTTPServer:
    """Create an ephemeral-port-capable API; turns are serialized around the graph."""
    turn_lock = threading.Lock()
    state_lock = threading.Lock()
    answer_condition = threading.Condition(state_lock)
    turns: dict[str, dict[str, object]] = {}
    answers: dict[str, str] = {}
    store = TaskStore(orchestrator._workflow_path)

    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, payload: object) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/api/state":
                with state_lock:
                    turn_snapshot = [dict(turn) for turn in turns.values()]
                self._json(
                    200,
                    {
                        "thread_id": orchestrator.thread_id,
                        "messages": orchestrator.get_messages(),
                        "plans": store.plans(),
                        "turns": turn_snapshot,
                    },
                )
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/turn":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > MAX_BODY:
                    raise ValueError("request body size is invalid")
                payload = json.loads(self.rfile.read(length))
                if isinstance(payload, dict) and "turn_id" in payload:
                    turn_id = payload.get("turn_id")
                    answer = payload.get("answer")
                    if not isinstance(turn_id, str) or not isinstance(answer, str):
                        raise ValueError("turn_id and answer must be strings")
                    if not answer.strip() or len(answer) > 20_000:
                        raise ValueError("answer must be non-empty and at most 20000 characters")
                    with answer_condition:
                        turn = turns.get(turn_id)
                        if turn is None or turn.get("status") != "needs_input":
                            self._json(409, {"error": "turn is not waiting for clarification"})
                            return
                        answers[turn_id] = answer.strip()
                        turn["status"] = "running"
                        turn.pop("question", None)
                        answer_condition.notify_all()
                    self._json(202, {"id": turn_id, "status": "running"})
                    return
                prompt = payload.get("prompt") if isinstance(payload, dict) else None
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("prompt must be a non-empty string")
                if len(prompt) > 20_000:
                    raise ValueError("prompt is too long")
                if not turn_lock.acquire(blocking=False):
                    self._json(409, {"error": "a turn is already running"})
                    return
                import uuid

                turn_id = uuid.uuid4().hex
                turn = {"id": turn_id, "status": "running", "prompt": prompt.strip()}
                with state_lock:
                    turns[turn_id] = turn

                def run_turn() -> None:
                    def clarify(question: str) -> str:
                        with answer_condition:
                            turn.update(status="needs_input", question=question)
                            answer_condition.notify_all()
                            answer_condition.wait_for(lambda: turn_id in answers)
                            return answers.pop(turn_id)

                    try:
                        reply = orchestrator.send(prompt.strip(), clarify=clarify)
                        with state_lock:
                            turn.update(status="completed", reply=reply)
                    except Exception as exc:
                        logger.exception("local API turn failed")
                        with state_lock:
                            turn.update(
                                status="failed",
                                error=redact(str(exc))[:300] or type(exc).__name__,
                            )
                    finally:
                        turn_lock.release()

                threading.Thread(target=run_turn, daemon=True).start()
                self._json(202, {"id": turn_id, "status": "running"})
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:
                logger.exception("local API turn failed")
                self._json(500, {"error": redact(str(exc))[:300] or type(exc).__name__})

        def log_message(self, _format: str, *_args: object) -> None:
            return

    class LoopbackServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def server_bind(self) -> None:
            self.address_family = __import__("socket").AF_INET
            super().server_bind()

        def server_close(self) -> None:
            try:
                store.close()
            finally:
                super().server_close()

    return LoopbackServer(("127.0.0.1", port), Handler)
