"""Persistent task planning, execution coordination, and local inspection."""

# The inline dashboard HTML/JavaScript intentionally contains long source lines.
# ruff: noqa: E501

from __future__ import annotations

import errno
import json
import re
import sqlite3
import threading
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage


def is_task_request(text: str) -> bool:
    """Detect requests likely to benefit from a persisted multi-step plan."""
    # Plan requests are explicit intent even when phrased as a short command
    # (for example, "cria um plano pra isso") rather than an implementation ask.
    plan_request = (
        r"\b(?:create|make|write|draft)\s+(?:a\s+)?plan\b|"
        r"\b(?:criar|crie|cria|faça|faca|monta|monte|elabore)\s+"
        r"(?:um\s+|o\s+)?(?:plano|planejamento)\b|"
        r"\bplaneje(?:m)?\s+(?:um\s+)?plano\b"
    )
    if re.search(plan_request, text, re.I):
        return True
    task_verbs = (
        r"implement|build|create|migrate|refactor|"
        r"planejar|planeje|planeja|planejem|planejamento|"
        r"implementar|implemente|implementei|construir|construa|"
        r"criar|crie|desenvolver|desenvolva|"
        r"adicionar|adicione|corrigir|corrija|"
        r"organizar|organize|configurar|configure|"
        r"fazer|faça|montar|monte"
    )
    conjunctions = r";|\b(?:then|after that|also|and)\b"
    return bool(
        re.search(conjunctions, text, re.I)
        or re.search(rf"\b(?:{task_verbs})\b.{{8,}}", text, re.I)
    )


class TaskStore:
    """SQLite task registry sharing a database with LangGraph checkpoints."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS plans (
              id TEXT PRIMARY KEY, request TEXT NOT NULL,
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              raw_output TEXT, planning_error TEXT
            );
            CREATE TABLE IF NOT EXISTS tasks (
              id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(id),
              description TEXT NOT NULL, dependencies TEXT NOT NULL, status TEXT NOT NULL,
              claimed_by TEXT, session_id TEXT NOT NULL, result TEXT,
              messages TEXT NOT NULL DEFAULT '[]', claimed_at TEXT,
              updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        plan_columns = {row["name"] for row in self._db.execute("PRAGMA table_info(plans)")}
        if "raw_output" not in plan_columns:
            self._db.execute("ALTER TABLE plans ADD COLUMN raw_output TEXT")
        if "planning_error" not in plan_columns:
            self._db.execute("ALTER TABLE plans ADD COLUMN planning_error TEXT")
        columns = {row["name"] for row in self._db.execute("PRAGMA table_info(tasks)")}
        if "claimed_at" not in columns:
            self._db.execute("ALTER TABLE tasks ADD COLUMN claimed_at TEXT")
        if "updated_at" not in columns:
            self._db.execute("ALTER TABLE tasks ADD COLUMN updated_at TEXT")
            self._db.execute(
                "UPDATE tasks SET updated_at=CURRENT_TIMESTAMP WHERE updated_at IS NULL"
            )
        self._db.commit()

    def create_plan(self, request: str, tasks: Sequence[Mapping[str, Any]]) -> str:
        plan_id = uuid4().hex
        if not isinstance(request, str) or not request.strip():
            raise ValueError("Plan request must not be empty")
        self._validate_tasks(tasks)
        ids = {task["id"] for task in tasks}
        if not ids or len(ids) != len(tasks):
            raise ValueError("Plan must contain uniquely identified tasks")
        for task in tasks:
            if not str(task.get("description", "")).strip():
                raise ValueError("Task descriptions must not be empty")
            dependencies = task.get("dependencies", [])
            if not isinstance(dependencies, list) or not all(
                isinstance(dependency, str) for dependency in dependencies
            ):
                raise ValueError("Task dependencies must be a list of task ids")
            if set(dependencies) - ids:
                raise ValueError("Task dependency does not exist")
        self._assert_acyclic(tasks)
        stored_ids = {task_id: f"{plan_id}:{task_id}" for task_id in ids}
        with self._lock, self._db:
            self._db.execute("INSERT INTO plans(id, request) VALUES (?, ?)", (plan_id, request))
            for task in tasks:
                self._db.execute(
                    "INSERT INTO tasks(id, plan_id, description, dependencies, status, session_id) "
                    "VALUES (?, ?, ?, ?, 'pending', ?)",
                    (
                        stored_ids[str(task["id"])],
                        plan_id,
                        str(task["description"]),
                        json.dumps([stored_ids[item] for item in task.get("dependencies", [])]),
                        f"executor-{uuid4().hex}",
                    ),
                )
        return plan_id

    def begin_plan(self, request: str, raw_output: str | None = None) -> str:
        plan_id = uuid4().hex
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO plans(id, request, raw_output) VALUES (?, ?, ?)",
                (plan_id, request, raw_output),
            )
        return plan_id

    def save_raw_output(self, plan_id: str, raw_output: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE plans SET raw_output=? WHERE id=?",
                (raw_output, plan_id),
            )

    @staticmethod
    def _validate_tasks(tasks: Sequence[Mapping[str, Any]]) -> None:
        if not isinstance(tasks, Sequence) or isinstance(tasks, (str, bytes)) or not tasks:
            raise ValueError("Plan must contain uniquely identified tasks")
        if any(not isinstance(task, Mapping) for task in tasks):
            raise ValueError("Each task must be an object")
        ids = [task.get("id") for task in tasks]
        if any(not isinstance(task_id, str) or not task_id.strip() for task_id in ids):
            raise ValueError("Task ids must be non-empty strings")
        if len(set(ids)) != len(ids):
            raise ValueError("Plan must contain uniquely identified tasks")
        for task in tasks:
            if not isinstance(task.get("description"), str) or not task["description"].strip():
                raise ValueError("Task descriptions must not be empty")
            dependencies = task.get("dependencies", [])
            if not isinstance(dependencies, list) or not all(
                isinstance(item, str) for item in dependencies
            ):
                raise ValueError("Task dependencies must be a list of task ids")
            if set(dependencies) - set(ids):
                raise ValueError("Task dependency does not exist")
        TaskStore._assert_acyclic(tasks)

    def attach_tasks(self, plan_id: str, tasks: Sequence[Mapping[str, Any]]) -> None:
        self._validate_tasks(tasks)
        with self._lock, self._db:
            if self._db.execute("SELECT 1 FROM plans WHERE id=?", (plan_id,)).fetchone() is None:
                raise KeyError(plan_id)
            for task in tasks:
                self._db.execute(
                    "INSERT INTO tasks(id, plan_id, description, dependencies, status, session_id) "
                    "VALUES (?, ?, ?, ?, 'pending', ?)",
                    (
                        f"{plan_id}:{task['id']}",
                        plan_id,
                        task["description"],
                        json.dumps([f"{plan_id}:{item}" for item in task.get("dependencies", [])]),
                        f"executor-{uuid4().hex}",
                    ),
                )

    def fail_plan(self, plan_id: str, error: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE plans SET planning_error=? WHERE id=?", (error, plan_id))

    @staticmethod
    def _assert_acyclic(tasks: Sequence[Mapping[str, Any]]) -> None:
        graph = {str(t["id"]): set(t.get("dependencies", [])) for t in tasks}
        visited: set[str] = set()

        def visit(node: str, active: set[str]) -> None:
            if node in active:
                raise ValueError("Task dependencies contain a cycle")
            if node in visited:
                return
            active.add(node)
            for dependency in graph[node]:
                visit(dependency, active)
            active.remove(node)
            visited.add(node)

        for node in graph:
            visit(node, set())

    def get_plan(self, plan_id: str) -> dict[str, Any]:
        with self._lock:
            plan = self._db.execute("SELECT * FROM plans WHERE id=?", (plan_id,)).fetchone()
            if plan is None:
                raise KeyError(plan_id)
            tasks = self._db.execute(
                "SELECT * FROM tasks WHERE plan_id=? ORDER BY rowid", (plan_id,)
            ).fetchall()
        return {
            "id": plan["id"],
            "request": plan["request"],
            "created_at": plan["created_at"],
            "raw_output": plan["raw_output"],
            "planning_error": plan["planning_error"],
            "tasks": [
                {
                    **dict(row),
                    "label": row["id"].split(":", 1)[-1],
                    "dependencies": json.loads(row["dependencies"]),
                    "dependency_labels": [
                        dependency.split(":", 1)[-1]
                        for dependency in json.loads(row["dependencies"])
                    ],
                    "messages": json.loads(row["messages"]),
                }
                for row in tasks
            ],
        }

    def plans(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = [
                row[0] for row in self._db.execute("SELECT id FROM plans ORDER BY created_at DESC")
            ]
        return [self.get_plan(plan_id) for plan_id in ids]

    def update(
        self,
        task_id: str,
        *,
        status: str,
        claimed_by: str | None = None,
        result: str | None = None,
        messages: Sequence[Mapping[str, str]] = (),
    ) -> None:
        if status not in {"pending", "running", "completed", "failed"}:
            raise ValueError("Invalid task status")
        with self._lock, self._db:
            self._db.execute(
                "UPDATE tasks SET status=?, claimed_by=?, result=?, messages=?, "
                "claimed_at=CASE WHEN ?='running' AND ? IS NOT NULL AND claimed_at IS NULL "
                "THEN CURRENT_TIMESTAMP ELSE claimed_at END, "
                "updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (
                    status,
                    claimed_by,
                    result,
                    json.dumps(list(messages)),
                    status,
                    claimed_by,
                    task_id,
                ),
            )

    def close(self) -> None:
        self._db.close()


class Planner:
    """Use an injected chat model to produce a validated dependency plan."""

    def __init__(self, model: Any, store: TaskStore) -> None:
        self.model, self.store = model, store

    def plan(self, request: str, clarify: Callable[[str], str] | None = None) -> str:
        """Iterate clarification before any durable plan/task creation."""
        prompt = (
            'Ask yourself: "Does it need any further clarification for the plan to be clear?" '
            "Return JSON {questions: [...], tasks: [...]} and only return tasks when questions is empty. "
            'Task shape: {"id":"task-1","description":"...","dependencies":[]}.'
        )
        current_request = request
        for _ in range(20):
            response = self.model.invoke(
                [
                    HumanMessage(
                        content=(prompt + "\nRequest and clarifications:\n" + current_request)
                    )
                ]
            )
            content = response.content
            raw = (
                content
                if isinstance(content, str)
                else json.dumps(content, ensure_ascii=False, default=str)
            )
            text = self._text_content(content)
            fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.I | re.S)
            text = fenced.group(1).strip() if fenced else text.strip()
            if text[:1] not in "[{":
                starts = [p for p in (text.find("["), text.find("{")) if p >= 0]
                if starts:
                    start = min(starts)
                    end = max(text.rfind("]"), text.rfind("}"))
                    if end > start:
                        text = text[start : end + 1]
            parsed = json.loads(text)
            questions = parsed.get("questions", []) if isinstance(parsed, dict) else []
            tasks = parsed.get("tasks") if isinstance(parsed, dict) else parsed
            if questions:
                if clarify is None:
                    return "Clarification needed: " + " ".join(str(q) for q in questions)
                answers = [clarify(str(question)) for question in questions]
                current_request += "\nClarifications:\n" + "\n".join(
                    f"- {q}: {a}" for q, a in zip(questions, answers, strict=True)
                )
                continue
            if not isinstance(tasks, list) or len(tasks) > 50:
                raise ValueError("Planner must return a task array of at most 50 items")
            TaskStore._validate_tasks(tasks)
            plan_id = self.store.create_plan(current_request, tasks)
            self.store.save_raw_output(plan_id, raw)
            return plan_id
        raise ValueError("Planner exceeded the clarification limit")

    @staticmethod
    def _text_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, Mapping):
            if isinstance(content.get("text"), str):
                return content["text"]
            return json.dumps(content, ensure_ascii=False, default=str)
        if isinstance(content, list):
            chunks = []
            for part in content:
                if isinstance(part, str):
                    chunks.append(part)
                elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
            if chunks:
                return "\n".join(chunks)
        raise ValueError("Planner response must contain text")


class Coordinator:
    """Claim dependency-ready tasks and persist executor outcomes."""

    def __init__(
        self,
        store: TaskStore,
        executor: Callable[[str, str], str],
        messages_reader: Callable[[str], Sequence[Mapping[str, str]]] | None = None,
    ) -> None:
        self.store, self.executor = store, executor
        self.messages_reader = messages_reader

    def run(self, plan_id: str) -> dict[str, Any]:
        while True:
            plan = self.store.get_plan(plan_id)
            remaining = [task for task in plan["tasks"] if task["status"] in {"pending", "failed"}]
            if not remaining:
                return plan
            complete = {task["id"] for task in plan["tasks"] if task["status"] == "completed"}
            ready = next(
                (task for task in remaining if set(task["dependencies"]) <= complete), None
            )
            if ready is None:
                return plan
            session_id = ready["session_id"]
            self.store.update(ready["id"], status="running", claimed_by=session_id)
            try:
                result = self.executor(ready["description"], session_id)
                messages = (
                    self.messages_reader(session_id)
                    if self.messages_reader is not None
                    else [{"role": "assistant", "content": result}]
                )
            except Exception as exc:
                self.store.update(
                    ready["id"],
                    status="failed",
                    claimed_by=session_id,
                    result=f"{type(exc).__name__}: {exc}",
                )
                return self.store.get_plan(plan_id)
            self.store.update(
                ready["id"],
                status="completed",
                claimed_by=session_id,
                result=result,
                messages=messages,
            )


def create_dashboard_server(
    store: TaskStore, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    """Create a read-only dashboard; non-loopback binding is explicitly rejected."""
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("Dashboard may only bind to localhost")
    if not 0 <= port <= 65535:
        raise ValueError("Dashboard port must be between 0 and 65535")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/api/plans":
                self._json(store.plans())
            elif self.path.startswith("/api/plans/"):
                try:
                    self._json(store.get_plan(self.path.removeprefix("/api/plans/")))
                except KeyError:
                    self.send_error(404)
            elif self.path == "/":
                body = b"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Harness task monitor</title><style>
body{font:15px system-ui;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#17212b}
h1{margin-bottom:.2rem}.muted{color:#607080}.plan{border:1px solid #ccd5dc;border-radius:10px;padding:1rem;margin:1rem 0}
.tasks{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:.8rem}
.task{border:1px solid #d9e0e5;border-left:5px solid #91a0ad;border-radius:8px;padding:.8rem}
.completed{border-left-color:#25845a}.running{border-left-color:#d69b1d}.failed{border-left-color:#c33}
.graph{width:100%;min-height:120px;max-height:360px;border:1px solid #e4e9ed;border-radius:8px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:.6rem;border-radius:5px}
</style><h1>Task monitor</h1><p class=muted>Local read-only view. Refreshes every 2 seconds.</p>
<main id=plans>Loading...</main><script>
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function graph(tasks){const w=760,row=105,cols=3,rows=Math.ceil(tasks.length/cols),h=Math.max(120,rows*row);
const point=i=>({x:125+(i%cols)*250,y:55+Math.floor(i/cols)*row});
const indexes=Object.fromEntries(tasks.map((t,i)=>[t.label,i]));
const edges=tasks.flatMap((t,i)=>t.dependency_labels.map(d=>indexes[d]).filter(j=>j!==undefined)
.map(j=>{const a=point(j),b=point(i);return '<path d="M'+a.x+' '+a.y+' L'+b.x+' '+b.y+
'" stroke="#8997a2" stroke-width="2" marker-end="url(#arrow)"/>'}));
const nodes=tasks.map((t,i)=>{const p=point(i);const color=t.status==='completed'?'#25845a':t.status==='running'?'#d69b1d':t.status==='failed'?'#c33':'#607080';
return '<g><rect x="'+(p.x-90)+'" y="'+(p.y-22)+'" width="180" height="44" rx="8" fill="white" stroke="'+color+'" stroke-width="3"/>'+
'<text x="'+p.x+'" y="'+(p.y+5)+'" text-anchor="middle" font-size="13">'+esc(t.label)+': '+esc(t.status)+'</text></g>'});
return '<svg class=graph viewBox="0 0 '+w+' '+h+'" role=img aria-label="Task dependency graph"><defs><marker id=arrow markerWidth=8 markerHeight=8 refX=7 refY=3 orient=auto><path d="M0,0 L0,6 L8,3 z" fill="#8997a2"/></marker></defs>'+edges.join('')+nodes.join('')+'</svg>'}
async function refresh(){const plans=await (await fetch('/api/plans')).json();
 document.querySelector('#plans').innerHTML=plans.map(p=>'<section class=plan><h2>'+esc(p.request)+'</h2><p class=muted>Plan '+esc(p.id)+'</p>'+
 (p.planning_error?'<p class=failed>Planning error: '+esc(p.planning_error)+'</p>':'')+
 '<details><summary>Planner output</summary><pre>'+esc(p.raw_output||'No planner output received yet')+'</pre></details>'+
 graph(p.tasks)+'<div class=tasks>'+p.tasks.map(t=>'<article class="task '+esc(t.status)+'"><strong>'+esc(t.label)+'. '+esc(t.description)+'</strong><p>Status: '+esc(t.status)+
'<br>Collected by: '+esc(t.claimed_by||'Not collected')+'<br>Depends on: '+esc(t.dependency_labels.join(', ')||'None')+
'</p><details><summary>Result and session messages</summary><pre>'+esc(t.result||'No result')+'</pre>'+
(t.messages||[]).map(m=>'<p><b>'+esc(m.role)+'</b><br>'+esc(m.content)+'</p>').join('')+'</details></article>').join('')+
'</div></section>').join('')||'<p>No task plans yet.</p>'}
refresh();setInterval(refresh,2000)</script>"""
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def _json(self, value: Any) -> None:
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            self.send_error(405)

        do_PUT = do_POST  # noqa: N815
        do_DELETE = do_POST  # noqa: N815

        def log_message(self, format: str, *args: Any) -> None:
            return

    candidate_port = port
    while candidate_port <= 65535:
        try:
            return ThreadingHTTPServer((host, candidate_port), Handler)
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            candidate_port += 1
    raise OSError(
        errno.EADDRINUSE,
        f"No available dashboard port at or above {port}",
    )
