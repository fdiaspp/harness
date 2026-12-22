# harness

A minimal, production-clean LangGraph harness: one generic orchestrator agent
inside a `StateGraph`, a small interactive CLI, a pluggable LLM connector layer
(Ollama by default), environment-based configuration and a test suite that runs
against fakes (no API key, no server, no network).

The goal is a thin, readable baseline you can fork and extend with real tools,
retrievers, or additional graph nodes without untangling framework scaffolding.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- [Ollama](https://ollama.com) reachable at `OLLAMA_HOST` (default
  `http://localhost:11434`), with the model you intend to use pulled:
  `ollama serve` and `ollama pull qwen3:8b`

## Setup

```bash
uv sync                 # creates .venv and installs runtime + dev dependencies
```

`uv sync` installs the project in editable mode. From the repository root, run
the executable Bash entrypoint directly:

```bash
./harness --version
./harness
```

The script delegates to the Python CLI through `uv`, forwarding all arguments.
If you add the repository root to `PATH`, you can call `harness` directly while
in the repository root.

The OpenTUI client is the default interactive experience:

```bash
./harness
```

If Bun is missing on Linux or macOS, Harness downloads the official installer
from `https://bun.sh/install`, displays the downloaded source, URL, size and
SHA-256 digest, and requires an interactive yes before executing the temporary
script with `bash` as the current user (never with `sudo`). Review the source
and installer behavior before consenting. Other platforms require manual Bun
installation.
Launcher resolution checks an executable `bun` on `PATH` first, then the
executable `~/.bun/bin/bun` fallback. A missing or non-executable fallback is
treated as missing Bun and cannot be used to launch the TUI.
If TUI packages are missing, Harness separately asks before running
`bun install --frozen-lockfile` in `tui/`; this uses the checked-in lockfile.
Use `./harness --cli` to launch the Python REPL instead.
The TUI starts a loopback-only Harness API process and stops it when the TUI
exits.

Without `uv`:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
python -m harness --cli
```

To keep local settings in a file, copy `.env.example` to `.env` and export it
before running; the harness reads the process environment only and never loads
`.env` on its own:

```bash
set -a; . ./.env; set +a
uv run python -m harness --cli
```

## Configuration

Agent definitions and runtime settings are loaded from YAML files in the fixed
`config/agents/` directory. Each file defines one agent or subagent, and agents
reference subagents by name. Invalid YAML, missing references, cycles, unknown
tools and filesystem tools without allowed roots fail fast with a sanitized
message and exit code `2`.

Use `--agent NAME` to select a definition. Without it, `orchestrator` is used.
The config directory defaults to `./config/agents` relative to the current
working directory. Set `HARNESS_AGENT_CONFIG_DIR` to load definitions from a
different directory, for example when invoking a globally available command.
Supported fields are `name`, `type`, `provider`, `model`, `temperature`,
`system_prompt`, `log_level`, `history_limit`, `recursion_limit`, `subagents`,
`tools` and `filesystem.allowed_roots`.

Example:

```yaml
name: orchestrator
type: agent
provider: ollama
model: qwen3:8b
system_prompt: |
  You are a concise, helpful orchestrator.
subagents:
  - researcher
```

Provider credentials remain provider SDK environment variables (for example
`OPENAI_API_KEY` or `OLLAMA_HOST`); they are never stored in YAML. The legacy
`HARNESS_*` environment variables remain available for the standalone
`load_settings()` API, but the CLI uses the selected YAML definition.

| Variable                 | Default                       | Description                                                        |
| ------------------------ | ----------------------------- | ------------------------------------------------------------------ |
| `HARNESS_PROVIDER`       | `ollama`                      | Connector selected from the provider registry                      |
| `HARNESS_MODEL`          | `qwen3:8b`                    | Model name passed to the connector |
| `HARNESS_TEMPERATURE`    | provider default              | Sampling temperature, `0.0`–`2.0`                                  |
| `HARNESS_SYSTEM_PROMPT`  | built-in orchestrator prompt  | System prompt sent with every turn                                 |
| `HARNESS_LOG_LEVEL`      | `INFO`                        | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`                  |
| `HARNESS_HISTORY_LIMIT`  | `40`                          | Max history messages sent to the model; `0` means unlimited        |
| `HARNESS_RECURSION_LIMIT`| `25`                          | LangGraph super-step limit per turn (guards runaway graphs)        |
| `HARNESS_CHECKPOINT_PATH` | `<workdir>/.harness/checkpoints.sqlite` | SQLite file used for durable LangGraph checkpoints and task workflows |
| `OLLAMA_HOST`            | `http://localhost:11434`      | Ollama host or HTTP(S) base URL; bare `host:port` values use HTTP, explicit unsupported schemes are rejected |

Provider credentials are **not** harness variables: they come from the provider
SDK's own variables (for example `OPENAI_API_KEY`). The harness never reads,
prints or logs them, and a redaction filter masks their values if they ever
appear in a log record or error message.

By default, durable state is stored in the current working directory's
`.harness/checkpoints.sqlite`. When `.harness` does not exist, an interactive
CLI asks before creating it; answering anything other than `y`/`yes` refuses
startup. Non-interactive stdin refuses to create a missing project environment.
Set `HARNESS_CHECKPOINT_PATH` to opt into an explicit location; this override is
shared by the agent and dashboard.

### Client context

Every model invocation receives a freshly generated client context as its own
`SystemMessage`, placed after the agent's system prompt and before the
conversation history:

```
Client context (generated for this request):
- Current working directory: /home/user/project
- Current UTC time: 2026-12-20T02:25:31Z
- Username: user
```

- The working directory is read when the call is made (the process cwd at that
  moment), and the timestamp is the current UTC time in ISO 8601 form.
- The username comes from the environment, preferring `USER` over `USERNAME`;
  the line is omitted when neither variable is set or both are blank.
- The context is rebuilt for every call: each turn, each iteration of the tool
  loop and each subagent delegation gets current values, never a stale copy.
- It is generated inside the call path and is **not** written to graph state,
  so conversation history and checkpoints stay free of time-sensitive machine
  details.

Tests inject the clock, workdir and environment through
`harness.context.build_client_context(now=..., workdir=..., environ=...)`, so
the suite stays deterministic. The block is advisory context for the model, not
an authorization input: tool policy and approvals remain enforced independently.

## Tools

Tools are opt-in per agent. A YAML allowlist names registered tools, and every
filesystem path a tool receives must stay inside the roots declared under
`filesystem.allowed_roots`:

```yaml
name: assistant
type: agent
tools:
  - os.read
  - os.write
  - os.delete
filesystem:
  allowed_roots:
    - workspace
```

| Tool | Behaviour |
| --- | --- |
| `os.read` | Reads a UTF-8 text file inside the allowed roots (`max_bytes`, default `200000`, max `5000000`) |
| `os.read` with `mode: list` | Lists the directory at `path` instead of reading a file (`max_entries`, default `1000`, max `10000`) |
| `os.write` | Creates or overwrites a UTF-8 text file (`create_parents` optional, default `false`) |
| `os.delete` | Deletes a file or symlink, or a directory tree with `recursive: true`; destructive and always approval-gated |

`os.read` keeps text mode as the default, so existing calls are unchanged and a
directory argument still fails there — now with a hint to use `mode: list`. In
list mode the result is a header line plus one line per entry, sorted by name:

```
.: 3 entries
dir   src
file  notes.txt (2048 bytes)
link  current -> releases/v1
```

Kinds are `dir`, `file` (with its size), `link` (with its target) or `other`.
Listing is read-only, needs no approval, and never follows a symlink, so an
entry that points outside the roots is reported as a `link` without being read;
a symlinked directory whose target is outside the roots is rejected like any
other escaping path. Beyond `max_entries` the listing is truncated and the
header reads `<path>: <n> of <total> entries (truncated)`.

Relative roots and relative tool paths resolve against the process working
directory. Paths are rejected when they contain `..`, resolve outside a root
(including through a symlink), or target an allowlisted root for deletion. Tool
names that are not registered fail configuration with the list of available
tools, and the `os.*` tools require at least one allowed root. Omitting `tools` keeps an agent
without tools, exactly as before, and the bundled `config/agents/*.yaml`
definitions declare no tools; add an allowlist to opt in per agent.

### Approval

Destructive calls are gated by an explicit `ApprovalPolicy` callable. It receives
a `ToolInvocation` (`tool`, `arguments`, `destructive`, `reason`) and returns
`True` only to approve. The default is `deny_all`, so a CLI process that does not
inject an approver refuses every delete with `ToolDeniedError` and leaves the
target untouched; a policy that raises is also treated as a denial. Embedders can
pass `approval=` to `cli._build_orchestrator` or call
`harness.tools.build_agent_tools(..., approval=...)`; `approve_all` exists for
tests and trusted automation only.

### Audit

Each tool outcome (`succeeded`, `failed`, `denied`) is appended to an `AuditLog`
and emitted on the `harness.tools.audit` logger with the tool, action (`read`,
`list`, `write` or `delete`), path and a redacted detail line. File contents and
listing entry names are never logged; a listing records only its entry count. A
host can read the in-memory events for observability or export them.

## Providers and connectors

`harness.connectors` is the only layer that knows a provider SDK:

- `LLMConnector` is the contract: a `name` plus
  `create_chat_model(model, *, temperature=None) -> BaseChatModel`.
- `register_connector` adds a connector class to the registry (a decorator);
  `get_connector(provider)` instantiates it, or raises `UnknownProviderError`
  listing what is available.
- `OllamaConnector` is the only bundled connector and the default. It reads
  `OLLAMA_HOST` (default `http://localhost:11434`) when a model is built,
  validates it as an `http(s)` URL, and imports `langchain_ollama.ChatOllama`
  lazily so a missing SDK becomes a sanitized initialization error.
- `harness.models.create_chat_model(settings)` resolves
  `HARNESS_PROVIDER` → connector, then `HARNESS_MODEL` → provider model. The CLI
  and the agent only ever see a `BaseChatModel`.

Adding a provider means writing one class and registering it; nothing in
`agent.py` or `cli.py` changes:

```python
@register_connector
class MyConnector(LLMConnector):
    name = "myprovider"

    def create_chat_model(self, model, *, temperature=None):
        from my_provider_sdk import ChatMyProvider

        kwargs = {"model": model}
        if temperature is not None:
            kwargs["temperature"] = temperature
        return ChatMyProvider(**kwargs)
```

```bash
HARNESS_PROVIDER=myprovider HARNESS_MODEL=some-model uv run python -m harness
```

## Usage

Interactive session:

```bash
uv run python -m harness --cli
```

```
Type a message, /help for commands, exit or Ctrl-D to quit.
you> summarize the trade-offs of in-memory vs. persistent checkpointers
assistant> ...
you> exit
```

Single turn (handy in scripts and smoke tests):

```bash
uv run python -m harness --prompt "list three risks of unbounded agent loops"
```

Commands available in the interactive loop:

| Command            | Effect                                        |
| ------------------ | --------------------------------------------- |
| `exit`, `quit`, `:q`, `/exit`, `/quit` | Leave the session (case-insensitive) |
| `/reset`           | Start a new conversation thread               |
| `/help`            | Show the command list                         |
| `Ctrl-D` (EOF)     | Leave the session                             |

Conversation history lives in the graph state, keyed by `thread_id`, and is held
in memory only: restarting the process starts a new conversation.

Exit codes: `0` success, `1` failed one-shot turn, `2` configuration or model
initialization error, `130` interrupted with `Ctrl-C`.

## Testing

```bash
uv run pytest              # full suite, offline
uv run pytest -q tests/test_cli.py
uv run ruff check .        # lint
uv run ruff format --check # formatting
```

Tests never call a provider: `tests/fake_model.py` implements
`BaseChatModel` with canned replies, scripted tool-call messages and recorded
prompts, connector tests replace `langchain_ollama.ChatOllama` with a recording
fake, and an autouse fixture clears `HARNESS_*`, provider credential and
`OLLAMA_HOST` variables so ambient configuration cannot leak into results.
`tests/test_connectors.py` covers provider selection, the `OLLAMA_HOST`
default/override/validation path, unknown providers and model construction;
`tests/test_cli.py` covers the interactive loop (exit/quit/EOF, blank lines,
`/reset`, `/help`) and the sanitized error paths. `tests/test_context.py` covers
the client context block (workdir, UTC timestamp, `USER`/`USERNAME` precedence,
omission) and asserts that the orchestrator refreshes it on every model call,
including tool loops, that it is never persisted in graph state, and that
subagent delegation receives its own fresh copy. The tool layer is covered by
`tests/test_tools_registry.py`, `tests/test_tools_config.py`,
`tests/test_tools_policy.py`, `tests/test_os_tools.py`,
`tests/test_tool_approval.py` and `tests/test_tool_injection.py`, all offline
and using `tmp_path` directories.

## Architecture

```
python -m harness
  └── harness.cli        argparse, REPL, one-shot mode, exit codes, sanitized errors
        ├── harness.agent_config  YAML files → validated agent catalog
        ├── harness.config     legacy environment settings → validated Settings
        ├── harness.logging_setup  stderr logging + credential redaction filter
        ├── harness.models     Settings → connector registry → BaseChatModel
        │     └── harness.connectors  LLMConnector contract, registry, OllamaConnector
        ├── harness.tools      tool registry, definitions, path policy, audit, os tools
        │     ├── harness.tools.definitions  tool metadata + error types
        │     ├── harness.tools.registry  registration, lookup, per-agent construction
        │     ├── harness.tools.policy   filesystem roots + ApprovalPolicy (default deny)
        │     ├── harness.tools.audit    AuditLog + redacted audit logger
        │     └── harness.tools.os_tools  os.read (text/list), os.write, os.delete
        ├── harness.context    fresh client context (workdir, UTC time, username)
        └── harness.agent      Orchestrator: LangGraph StateGraph + checkpointer
                                  START → orchestrator → (tools) → END
```

- **One node, one responsibility.** `orchestrator` is the only place the model
  is called, so the control flow stays inspectable and easy to test.
- **Injected model.** `Orchestrator` accepts any `BaseChatModel`, which is what
  makes the suite offline and deterministic; it never imports a connector.
- **YAML-defined agents.** Every file in `config/agents/` defines one agent;
  subagent references are resolved and validated before model creation.
- **Subagent tools.** Each referenced subagent is exposed to its parent as a
  `delegate_to_<name>` tool and runs with its own YAML model and prompt.
- **Extensible tools.** `harness.tools` registers tool definitions with
  factories; agents opt in through a YAML allowlist. All filesystem access is
  validated against `filesystem.allowed_roots`, and destructive deletion needs an
  explicit approval callable whose default denies.
- **Namespaced tools.** Agents may opt into registered tools such as
  `os.read`, `os.write`, and `os.delete` through a YAML allowlist. Filesystem
  tools require explicit `filesystem.allowed_roots`; destructive operations use
  a host approval policy that denies by default.
- **Provider isolation.** Only `harness.connectors` imports a provider SDK, and
  it does so lazily inside the connector; the factory resolves
  `HARNESS_PROVIDER` through the registry and hands back a `BaseChatModel`.
- **Durable graph-owned memory.** A SQLite `SqliteSaver` checkpointer keyed by
  `thread_id` keeps conversation state inside LangGraph across process restarts;
  `/reset` rotates the thread id without deleting old checkpoints. `close()`
  closes the checkpointer connection for embedding applications.
- **Task workflows.** Multi-step implementation/build requests are sent to the
  configured model for iterative clarification before JSON task decomposition.
  The planner repeatedly checks whether the plan needs further clarification;
  the interactive CLI asks each resulting question and sends the answer back to
  the planner. The local API exposes `needs_input` on the existing turn and
  accepts each answer as `{"turn_id":"...","answer":"..."}` until planning
  finishes. No plan or task row is created until the planner returns an
  unambiguous task list. The SQLite workflow registry
  validates dependency graphs, gives each task a stable executor session ID,
  runs dependency-ready tasks, and persists claims, status, results, and reply
  messages in the same database file as LangGraph checkpoints. The request and
  raw planner output are stored with accepted plans. Malformed plans are
  rejected before execution. Executors are
  currently scheduled sequentially, even when multiple branches are ready.
- **Local inspection.** `create_dashboard_server(store)` serves a read-only
  task dependency graph, task details and executor messages. Run
  `harness --dashboard` in a second terminal to serve it on
  `127.0.0.1:8765` (or choose `--dashboard-port`). If the selected port is
  occupied, it tries successive ports up to `65535`; only loopback bindings are
   accepted. It refreshes from SQLite and does not provide mutation endpoints.
- **OpenTUI terminal client.** The optional TypeScript client in `tui/` uses
  OpenTUI and talks to the unchanged Python/LangGraph runtime through a
  loopback-only JSON API. Install the Python project and TUI dependencies, then
   run `harness` (or `./harness` from the repository root); this is the default
   interactive mode. Use `--cli` for the Python REPL. Bun bootstrap and TUI
   dependency installation each require explicit interactive consent.
   The
  client starts `harness --api --api-port 0`, reads the selected port from the
  `HARNESS_API_URL` startup line, and terminates the API child on exit. Turns
  are serialized because the conversation thread is shared. `GET /api/state`
  exposes persisted messages and workflow plans;
  `POST /api/turn` accepts `{ "prompt": "..." }`. The TUI shows an animated
  working indicator while a turn or clarification answer is processing and
  clears it on completion, failure, or when input is requested. No model
  thoughts or unverified progress are shown; token-level model/tool events are
  not streamed yet.
- **Bounded prompts.** `build_prompt` applies `HARNESS_HISTORY_LIMIT` and
  advances the window to a human message so the model never receives a
  conversation truncated mid-exchange.
- **Fresh client context.** Every model call receives a separately generated
  `SystemMessage` with the current workdir, UTC timestamp and `USER`/`USERNAME`
  value. The orchestrator node rebuilds it on each invocation (so tool-loop
  iterations are fresh) and subagent delegation does the same; the generated
  text never enters graph state, so history and checkpoints stay clean.
- **Sanitized observability.** Logs go to stderr with timestamps and logger
  names; tracebacks are logged at `DEBUG` only, and every record is rendered
  through a `RedactingFormatter` (plus a `RedactionFilter`) that masks
  credential values in both the message and the traceback.

### Project layout

```
pyproject.toml            uv/hatchling project metadata, ruff and pytest config
src/harness/
  __main__.py             python -m harness entry point
  cli.py                  argument parsing, REPL, one-shot mode
  config.py               environment configuration and validation
  agent_config.py         YAML agent catalog, schema and graph validation
  connectors.py           LLMConnector contract, provider registry, Ollama connector
  logging_setup.py        logging configuration and redaction
  models.py               chat model factory (Settings → connector → BaseChatModel)
  context.py              fresh per-call client context (workdir, UTC time, username)
  agent.py                orchestrator node, graph, conversation wrapper
  tools/
    __init__.py           public tool-layer exports
    definitions.py        ToolDefinition, built-in definitions, tool error types
    registry.py           registration, lookup and per-agent tool construction
    policy.py             filesystem root policy and ApprovalPolicy (default deny)
    audit.py              AuditEvent, AuditLog and the redacted audit logger
    os_tools.py           os.read (text + directory listing), os.write, os.delete
tests/
  fake_model.py           offline BaseChatModel implementation (tool calls supported)
  conftest.py             env isolation and fixtures
  test_agent.py           graph, prompt windowing, conversation memory
  test_cli.py             REPL, commands, error handling, exit codes
  test_config.py          configuration parsing and validation
  test_connectors.py      provider selection, Ollama host/config, model construction
  test_logging_setup.py   redaction behaviour
  test_context.py         client context contents and per-call freshness
  test_tools_registry.py  built-in/custom registration and tool construction
  test_tools_policy.py    path containment, traversal, symlinks and approvals
  test_os_tools.py        read/write/delete semantics and audit outcomes
  test_tool_approval.py   default denial and explicit approval behaviour
  test_tools_config.py    YAML allowlists, filesystem roots, validation errors
  test_tool_injection.py  tools wired into the graph, orchestrator and CLI
docs/technical-spec.md    implementation specification
```

## Extending

- **Add a provider:** subclass `LLMConnector`, decorate it with
  `@register_connector`, and select it with `HARNESS_PROVIDER` (see
  [Providers and connectors](#providers-and-connectors)).
- **Add tools:** declare a `ToolDefinition` and decorate a factory with
  `@register_tool` (re-exported by `harness.tools`), then list its name in an
  agent YAML `tools` allowlist. Policy, audit and approval dependencies arrive
  through `ToolContext`, so the agent graph does not change:

  ```python
  from harness.tools import ToolContext, ToolDefinition, register_tool

  HTTP_GET = ToolDefinition(name="http.get", description="Fetch a URL.")


  @register_tool(HTTP_GET)
  def build_http_get(context: ToolContext): ...
  ```
- **Checkpoint storage:** set `HARNESS_CHECKPOINT_PATH` to an application-owned,
  writable SQLite path. Protect this file as conversation data; checkpoints are
  not automatically expired or deleted.
- **Workflow dashboard:** applications can start `create_dashboard_server` with
  an open `TaskStore` to inspect plans. Keep it on loopback; it is intentionally
  unauthenticated and must not be exposed on a network interface.
  (`langgraph-checkpoint-postgres`, `-sqlite`) in `Orchestrator._build_graph`.
- **Add policy:** add a guard node before `orchestrator` for input validation
  and rate limiting.

## Limitations

- History is in-memory and per-process; nothing survives a restart.
- Ollama is the only bundled connector; other providers need a small connector
  class (no code changes outside `connectors.py`).
- Tools are limited to the built-in filesystem set plus any you register; there
  are no HTTP, shell or browser tools.
- `os.read` listing is one directory per call: no recursive traversal, glob
  patterns or file-content search, and every listing is capped by `max_entries`.
- Approval is an injected callable, not an interactive prompt: the CLI defaults
  to denying every deletion, and there is no approval UI yet.
- No streaming or multi-agent routing beyond tool-based subagent delegation.
- The redaction filter masks known secret values and secret-looking env vars;
  it is a safety net, not a substitute for never logging payloads.
