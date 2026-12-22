---
name: harness-technical-spec
description: Technical specification for a YAML-configured LangGraph CLI harness with agents, subagents, an extensible tool layer, a pluggable LLM connector layer, sanitized logging and offline tests.
---

# Technical Specification: LangGraph CLI Harness

## 1. Overview

**Problem.** Teams adopting LangGraph need a trustworthy starting point: a
repository that already answers the boring but load-bearing questions (how the
graph is wired, how configuration is validated, how the CLI behaves on EOF and
errors, how logs avoid leaking credentials, how tests run without a provider
key) so that domain work can start immediately.

**Proposed solution.** A small Python package, `harness`, that exposes:

- a LangGraph `StateGraph` with exactly one node, `orchestrator`, driven by an
  injected `BaseChatModel`;
- a minimal LLM connector layer: an `LLMConnector` contract, a provider
  registry selected by `HARNESS_PROVIDER`, and an Ollama connector
  (`langchain-ollama`) as the default provider;
- durable conversation memory held by a SQLite checkpointer keyed by `thread_id`;
- a per-call client context (`harness.context`) injected as its own
  `SystemMessage`: current working directory, UTC timestamp and
  `USER`/`USERNAME`, regenerated on every model invocation and kept out of graph
  state;
- an extensible tool layer (`harness.tools`) with a registry, per-agent YAML
  allowlists, filesystem root policy, a default-deny approval interface, an
  audit trail and built-in `os.read`/`os.write`/`os.delete`;
- an interactive CLI (`python -m harness`) with one-shot mode, `exit`/`quit`/EOF
  handling and sanitized error output;
- strict YAML agent configuration under `config/agents/`, plus provider environment variables;
- sanitized logging with credential redaction;
- an offline test suite built on a fake `BaseChatModel` and fake provider SDKs.

**Rationale.** Every behaviour that is hard to retrofit later (model injection,
provider isolation, configuration validation, redaction, EOF handling, offline
tests) is present from the first commit. The tool layer adds one more such
behaviour: filesystem access is policy-checked and destructive calls fail closed
unless a host explicitly approves them.

**Expected impact.** A new contributor can read the whole runtime path in one
sitting, run the suite offline in under a second, and extend the graph (tools,
durable checkpoints, guard nodes) or add a provider connector without fighting
the scaffolding.

## 2. Goals

1. Provide a runnable LangGraph application with a single generic orchestrator
   agent, invocable via `python -m harness` and the `harness` console script.
2. Make every runtime setting configurable through `HARNESS_*` environment
   variables with fail-fast validation.
3. Keep the model replaceable by injection so tests and local experiments never
   require a provider API key or network access.
4. Isolate provider knowledge behind one small connector contract, selected by
   configuration, so the CLI and the graph never import a provider SDK.
5. Offer a predictable interactive loop with explicit exit semantics (`exit`,
   `quit`, EOF) and non-crashing error recovery.
6. Guarantee that logs, error messages and tracebacks are sanitized (no
   credential values, no raw exception dumps at default log levels).
7. Ship a test suite that is deterministic, offline, and covers configuration,
   connectors, graph behaviour, CLI flows and redaction.
8. Document setup, configuration, usage, testing and architecture in `README.md`
   and the design in this specification.
9. Provide an extensible tool architecture with per-agent allowlists, a
   filesystem root policy, explicit default-deny approval for destructive calls,
   and an audit trail, without changing behaviour for agents that declare no
   tools.

## 3. Non-Goals

- Tool calling beyond the registered filesystem tools (`os.read`, `os.write`,
  `os.delete`); no HTTP, shell, browser or retrieval tools ship in-tree.
- An interactive approval UI or approval persistence; approval is an injected
  callable that defaults to denial.
- Retrieval, RAG, or any external integration beyond the chat model provider and
  the filesystem tools.
- Provider fallback chains, routing between providers per request, or provider
  load balancing; one provider is active per process.
- Connectors beyond Ollama (the contract and registry exist so they are cheap to
  add, not so they ship now).
- Multi-agent routing, supervisor patterns, subgraphs, or human-in-the-loop
  interrupts.
- PostgreSQL persistence, multi-user tenancy, or network-accessible services.
- Token-level streaming responses.
- Authentication/authorization, multi-tenancy, quotas, or billing.
- Prompt evaluation, benchmarking, or guardrail/Moderation layers.
- Container images, CI pipelines, and deployment automation (documented as
  follow-up work only).
- Auto-loading `.env` files (the process environment is the only source).

## 4. Scope

**In scope**

- Python package `harness` (src layout) with modules `cli`, `config`,
  `logging_setup`, `connectors`, `models`, `agent`, `agent_config`,
  `subagent_tools` and the `tools` package (`definitions`, `registry`, `policy`,
  `audit`, `os_tools`), plus `__main__`.
- `pyproject.toml` using hatchling + uv, with ruff and pytest configuration;
  runtime dependencies `langchain-core`, `langgraph` and `langchain-ollama`.
- `README.md`, this specification, `.env.example`, `.gitignore`.
- Tests: `test_config.py`, `test_connectors.py`, `test_logging_setup.py`,
  `test_agent.py`, `test_cli.py`, `test_agent_config.py`,
  `test_tools_registry.py`, `test_tools_policy.py`, `test_os_tools.py`,
  `test_tool_approval.py`, `test_tools_config.py`, `test_tool_injection.py`,
  offline fake model in `tests/fake_model.py`.
- LLM connector layer: `LLMConnector` contract, `register_connector` registry,
  `get_connector` factory, `OllamaConnector` (default provider).
- CLI surface: interactive REPL, `--prompt/-p` one-shot mode, `--version`,
  `--dashboard`, commands `/reset`, `/help`, `exit`, `quit`, `:q`, `/exit`,
  `/quit`, EOF.
- Local SQLite task planning/execution registry, LangGraph checkpoint persistence,
  and a loopback-only read-only task dashboard.

**Out of scope**

- Everything listed in section 3.
- Package publication to an index; release automation.

## 5. Assumptions

1. Python 3.11 or newer is available; the reference environment is 3.12.
2. `uv` is available for dependency management; `pip install -e .` remains a
   supported fallback.
3. An Ollama server is reachable at `OLLAMA_HOST` (default
   `http://localhost:11434`) and the model named by `HARNESS_MODEL` has been
   pulled. `langchain-ollama` is installed as a project dependency; other
   providers require installing their SDK and registering a connector.
4. `HARNESS_PROVIDER` names a registered connector (default `ollama`) and
   `HARNESS_MODEL` names a model that connector understands; the harness never
   hardcodes a provider-specific model.
5. A single process serves a single user. SQLite persists sessions and task
   workflows across restarts; the local dashboard is a separate process.
6. Terminal stdin is line-buffered; `Ctrl-D` produces EOF on `readline()`.
7. Logs go to stderr, replies go to stdout, so shell pipelines stay clean.
8. Provider errors surface as ordinary Python exceptions from
   `BaseChatModel.invoke`.
9. The LangGraph runtime supports `StateGraph`, `MessagesState`,
    `SqliteSaver` and `config={"configurable": {"thread_id": ...}}`
    (LangGraph 1.x line, pinned `>=1.0,<2.0`).
10. No regulatory or data-residency obligations apply to locally persisted
    prompts and checkpoints.
11. Tool file contents are UTF-8 text; binary files are rejected. The process
    runs with the OS user's filesystem permissions, and `filesystem.allowed_roots`
    is the additional application-level boundary.
12. A host that wants destructive tools supplies an approval callable; without
    one, `os.delete` is denied by design.

## 6. Functional Requirements

**FR-1 — Package entry points.** `python -m harness` and the `harness` console
script both invoke `harness.cli.main` and exit with its integer return code.

**FR-2 — Interactive loop.** With no arguments the CLI reads stdin line by line,
sends each non-empty line as a user turn, writes the reply to stdout, and
continues until an exit condition is met.

**FR-3 — Exit commands.** Inputs `exit`, `quit`, `:q`, `/exit`, `/quit`
(case-insensitive, surrounding whitespace ignored) terminate the loop with exit
code 0 without sending a model request.

**FR-4 — EOF handling.** End of input (Ctrl-D) terminates the loop with exit
code 0 without raising `EOFError` and without sending a model request.

**FR-5 — Blank input.** Empty or whitespace-only lines are ignored and never
produce a model request.

**FR-6 — Reset command.** `/reset` (or `reset`) rotates the conversation
`thread_id`, so subsequent turns start with no history, and prints
`conversation reset`.

**FR-7 — Help command.** `/help` (or `help`) prints the command list to stdout
and does not call the model.

**FR-8 — One-shot mode.** `--prompt TEXT` (alias `-p`) sends exactly one turn,
prints the stripped reply followed by a newline to stdout, and exits 0. An empty
or whitespace-only prompt prints an error to stderr and exits 1.

**FR-9 — Version.** `--version` prints `harness <version>` and exits 0.

**FR-10 — Environment configuration.** The CLI reads `HARNESS_PROVIDER`,
`HARNESS_MODEL`, `HARNESS_TEMPERATURE`, `HARNESS_SYSTEM_PROMPT`,
`HARNESS_LOG_LEVEL`, `HARNESS_HISTORY_LIMIT` and `HARNESS_RECURSION_LIMIT`, and
the Ollama connector reads `OLLAMA_HOST`; empty values are treated as unset and
defaults apply (see section 10).

**FR-11 — Configuration validation.** Invalid values raise
`ConfigurationError`; the CLI prints `configuration error: <sanitized message>`
to stderr and exits 2 before creating any model.

**FR-12 — Model construction failure.** If the provider package is missing, the
provider is unknown, or the provider endpoint is invalid, the CLI prints
`model initialization failed: <sanitized message>` to stderr and exits 2; the
process must not hang or prompt.

**FR-13 — Orchestrator graph.** The graph contains exactly one node,
`orchestrator`, with edges `START → orchestrator → END`, state type
`MessagesState`, and a SQLite `SqliteSaver` checkpointer keyed by `thread_id`.

**FR-14 — System prompt.** When `HARNESS_SYSTEM_PROMPT` is non-empty, every
model request starts with a `SystemMessage` carrying it; when empty, no system
message is sent.

**FR-15 — Conversation memory.** Turns sharing a `thread_id` accumulate
messages in graph state; the model request for turn *n* contains the previous
turns' messages plus the new human message.

**FR-16 — History window.** When `HARNESS_HISTORY_LIMIT > 0` and the state
exceeds that many messages, only the last *N* messages are sent, and the window
is advanced to the next `HumanMessage` so requests never start mid-exchange.
`0` disables the window.

**FR-17 — Reply extraction.** String content is returned stripped; block
content returns the concatenation of `type == "text"` blocks. An empty result is
rendered as `(empty reply)` in the REPL.

**FR-18 — Runtime error resilience.** A model exception during a REPL turn
writes `error: <sanitized message>` to stderr, keeps the session alive and
preserves prior history; the same failure in one-shot mode exits 1.

**FR-19 — Sanitized logging.** Logs are written to stderr with
`%(asctime)s %(levelname)-8s %(name)s: %(message)s`; values of secret-looking
environment variables (`KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`,
`CREDENTIAL`, `AUTH`, length ≥ 8) are replaced by `***` in both message and
traceback text. The handler uses a `RedactingFormatter` (renders, then masks) so
exception text is sanitized, with a `RedactionFilter` as a second layer.

**FR-20 — Debug-only tracebacks.** Full tracebacks are emitted only through the
logger at `DEBUG` level; default output never contains raw exception reprs.

**FR-21 — Test seam.** `main()` accepts an optional keyword-only `orchestrator`
so tests can run the real CLI code paths against a fake model.

**FR-22 — Interrupt handling.** `Ctrl-C` (`KeyboardInterrupt`) during a session
writes a newline to stderr, logs the interruption, and exits with code 130
without a traceback.

**FR-23 — Connector contract.** `harness.connectors.LLMConnector` is an abstract
base class exposing a `name` and
`create_chat_model(model, *, temperature=None) -> BaseChatModel`. No other module
imports a provider SDK, and `harness.agent` / `harness.cli` depend only on
`BaseChatModel`.

**FR-24 — Connector registry.** `register_connector` registers a connector class
under its lowercased `name` (usable as a decorator), `available_providers()`
returns the sorted names, and `get_connector(provider)` instantiates the
registered class case-insensitively. An unregistered provider raises
`UnknownProviderError` whose message names the requested provider and the
available ones. Connectors are instantiated per model build so provider
environment is read at construction time, not at import time.

**FR-25 — Ollama connector and host.** `OllamaConnector` (registered as
`ollama`, the default provider) builds `langchain_ollama.ChatOllama` with
`model=HARNESS_MODEL` and `base_url=OLLAMA_HOST` (default
`http://localhost:11434`). Blank `OLLAMA_HOST` means the default; a value that
is not an `http`/`https` URL with a host raises `ConfigurationError`. Trailing
slashes are stripped. `temperature` is passed only when `HARNESS_TEMPERATURE` is
set. The SDK import is lazy so a missing package is an initialization error.

**FR-26 — Provider and model validation.** `HARNESS_PROVIDER` must be a
lowercase identifier (`[a-z][a-z0-9_-]*`) and is lowercased on load.
`HARNESS_MODEL` must be a non-empty string without whitespace; model tags
containing `:` (for example `qwen3:8b`) are valid model names, and the harness
never substitutes a provider-specific default at build time.

**FR-27 — Factory contract.** `harness.models.create_chat_model(settings)`
resolves `settings.provider` through the registry, delegates construction with
`settings.model` and `settings.temperature`, and raises `TypeError` if the
connector returns anything that is not a `BaseChatModel`.

**FR-28 — Tool registry.** `harness.tools` exposes `ToolDefinition`
(`name`, `description`, `destructive`, `requires_approval`,
`requires_filesystem`), `register_tool(definition)` (a decorator rejecting
duplicate names), `available_tools()` (sorted names), `get_tool_definition(name)`
and `build_tool(s)` over a `ToolContext` (filesystem policy, audit log, approval
policy). An unknown name raises `UnknownToolError` listing available tools, and a
factory whose tool name differs from its definition is rejected.

**FR-29 — Per-agent tool configuration.** An agent YAML may declare
`tools: [<name>, ...]` and `filesystem.allowed_roots: [<path>, ...]`.
`AgentDefinition` exposes `tools` and `allowed_roots` as ordered, de-duplicated
tuples defaulting to empty. Unknown tools fail catalog loading with
`ConfigurationError`; the built-in `os.*` tools require at least one allowed
root; omitting both fields yields no tools (existing behaviour).

**FR-30 — Filesystem policy.** `FileSystemPolicy` resolves a path against a base
directory, rejects blank paths, null bytes and `..` segments, and requires both
the lexical path and its canonical (symlink-resolved) form to stay inside an
allowlisted root. Roots are absolute, canonicalized and de-duplicated; an empty
policy fails closed for every path. Deleting an allowlisted root itself is
refused.

**FR-31 — Approval interface.** `ApprovalPolicy` is
`Callable[[ToolInvocation], bool]`; `ToolInvocation` carries `tool`, `arguments`,
`destructive` and `reason`. The default is `deny_all`; `approve_all` exists for
tests and trusted automation. `require_approval` denies when no policy is
configured, when the policy returns false, or when the policy raises.

**FR-32 — Read and write tools.** `os.read` returns UTF-8 text from a regular
file inside the roots, rejecting missing paths, directories, non-regular files,
invalid UTF-8 and files larger than `max_bytes` (default `200000`, maximum
`5000000`). With `mode="list"` it lists the directory at the path instead of
reading a file; `mode="text"` (default) keeps the pre-existing read behaviour.
`os.write` creates or overwrites a UTF-8 file inside the roots,
refusing directories and missing parents unless `create_parents=true`.

**FR-32a — Directory listing through `os.read`.** `os.read` accepts
`mode` (`text` | `list`, default `text`), `max_bytes` and `max_entries`
(default `1000`, maximum `10000`). In list mode the path must resolve inside the
roots and be an existing directory; files, missing paths and escaping paths are
rejected under the same policy as reads. The output is one header line
(`<path>: <n> entries`, or `<path>: <n> of <total> entries (truncated)`) followed
by one line per entry, sorted by name: `dir`, `file` (with its size in bytes),
`link` (with its target) or `other`. Symlinks are reported, never followed, so a
listing cannot expand access outside the allowed roots (a symlinked directory
outside the roots is rejected when it is the requested path). Listing is
non-destructive, requires no approval, and audits `action="list"` with the entry
count as detail.

**FR-33 — Delete tool.** `os.delete` deletes files and symlinks (removing the
link, not its target) and, with `recursive=true`, directory trees. Every
deletion requires explicit approval; directory targets without `recursive=true`
are rejected before approval is requested. Missing paths and roots are rejected.

**FR-34 — Tool audit.** Every tool outcome (`succeeded`, `failed`, `denied`) is
appended to an `AuditLog` and emitted on `harness.tools.audit` with tool, action,
path and a redacted, length-bounded detail. File contents are never audited.

**FR-35 — Tool injection.** `cli._build_orchestrator` builds tools from the
selected agent's allowlist and roots and injects them into `Orchestrator`
(subagent delegation tools still added). The graph adds a `tools` node with a
conditional edge when tools exist and keeps `START → orchestrator → END`
otherwise. Hosts may inject `approval`, `audit` and `base_dir` explicitly; the
default connector path performs no approval.

**FR-36 — Client context.** Every model invocation receives a freshly generated
client context as a separate `SystemMessage`, after the agent system prompt and
before the conversation history. The block contains the current working
directory (resolved at call time), the current UTC timestamp in
`YYYY-MM-DDTHH:MM:SSZ` form, and the username read from the environment with
`USER` preferred over `USERNAME`; the username line is omitted when neither
variable holds a non-blank value. The context is rebuilt on every invocation,
including each iteration of the tool loop and each subagent delegation, and is
never written to graph state. `harness.context.build_client_context` accepts
`workdir`, `now` and `environ` for deterministic tests.

**FR-37 — Durable sessions.** A local SQLite `SqliteSaver` persists LangGraph
checkpoints by `thread_id`; `/reset` rotates the active thread without deleting
earlier sessions.

**FR-38 — Task planning.** Requests recognized as multi-step work are decomposed
into validated JSON microtasks with dependencies. The planner may ask iterative
clarifying questions; answers are incorporated before a final task list is
accepted. No plan record is created until the planner returns a valid task list.
Invalid, cyclic, malformed, or oversized plans are rejected before execution.
The accepted raw planner output is persisted with the plan.

**FR-39 — Task coordination.** Every task has a distinct executor session ID.
The coordinator claims dependency-ready tasks, records status/results/messages,
and allows later tasks to run only after their dependencies complete.

**FR-40 — Local dashboard.** `harness --dashboard` serves a read-only task graph,
task descriptions, states, claims, results and executor messages on loopback.
Non-loopback binding is rejected.

## 7. Non-Functional Requirements

| Attribute | Requirement |
| --- | --- |
| Performance | A CLI turn adds < 50 ms of overhead beyond model latency; startup (import + model construction) < 2 s on the reference machine. |
| Test speed | Full suite completes in < 5 s with no network access (`pytest` observed ≈ 0.3 s). |
| Determinism | Tests contain no sleeps, no wall-clock assertions, no network calls, and clear ambient `HARNESS_*`/credential/`OLLAMA_HOST` variables. |
| Reliability | Invalid configuration and provider failures always produce a defined exit code (0/1/2/130) and never an unhandled traceback on stdout. |
| Availability | Not applicable beyond process-level: no service, no uptime objective. |
| Scalability | Local single-user SQLite persistence; dependency-ready task paths are currently executed sequentially. |
| Security | No secrets in code or logs; credential redaction on every log record; no `eval`/`exec`; user input treated as data only. |
| Privacy | Prompts, replies and checkpoints are persisted locally in SQLite; the dashboard is loopback-only and has no mutation endpoints. |
| Observability | Structured-enough stderr logs at INFO (session start/end, model init, reset) and DEBUG (prompt sizes, tracebacks); exit codes are stable and documented. |
| Maintainability | One module per concern, ruff-clean (E,F,I,N,UP,B,C4,SIM,RUF), line length 100, no cyclic imports; the tool layer sits behind one registry and one `ToolContext`. |
| Accessibility | Terminal output is plain ASCII/UTF-8 text with no colour dependency; commands are documented in `/help`. |
| Portability | Linux/macOS/Windows shells with Python ≥ 3.11; no OS-specific APIs. |
| Idempotency | `/reset` and `--version` are idempotent; turns are not, by design (chat semantics). |
| Compatibility | Public surfaces are additive-only: env var names, CLI flags, exit codes and the `Orchestrator` constructor signature are treated as contracts. |

## 8. Architecture / Technical Design

**Components and responsibilities**

| Component | File | Responsibility |
| --- | --- | --- |
| CLI | `src/harness/cli.py` | argparse, REPL, one-shot mode, command handling, exit codes, sanitized error rendering |
| Config | `src/harness/config.py` | `HARNESS_*` → validated `Settings` (frozen dataclass, `ConfigurationError`) |
| Logging | `src/harness/logging_setup.py` | root logger configuration on stderr, `RedactionFilter`, `RedactingFormatter`, `redact()` |
| Connectors | `src/harness/connectors.py` | `LLMConnector` contract, `register_connector`/`get_connector`/`available_providers`, `OllamaConnector`, `UnknownProviderError` |
| Model factory | `src/harness/models.py` | `Settings` → connector → `BaseChatModel`, temperature optional |
| Client context | `src/harness/context.py` | `build_client_context`, `resolve_username`; fresh workdir/UTC/user block per model call |
| Agent | `src/harness/agent.py` | `build_prompt`, `extract_text`, `Orchestrator` (graph + memory) |
| Agent config | `src/harness/agent_config.py` | YAML catalog, tool allowlists, filesystem roots, subagent validation |
| Subagent tools | `src/harness/subagent_tools.py` | `delegate_to_<name>` tools |
| Tool definitions | `src/harness/tools/definitions.py` | `ToolDefinition`, built-in metadata, `ToolError` hierarchy |
| Tool registry | `src/harness/tools/registry.py` | registration, lookup, `ToolContext`, per-agent construction |
| Tool policy | `src/harness/tools/policy.py` | filesystem roots, `ToolInvocation`, `ApprovalPolicy`, default deny |
| Tool audit | `src/harness/tools/audit.py` | `AuditEvent`, `AuditLog`, redacted logging |
| OS tools | `src/harness/tools/os_tools.py` | `os.read` (text read and directory listing), `os.write`, `os.delete` |
| Entry point | `src/harness/__main__.py` | `sys.exit(main())` for `python -m harness` |
| Test fake | `tests/fake_model.py` | `FakeChatModel(BaseChatModel)` with canned replies and recorded prompts |

**Control flow (textual diagram)**

```
stdin ──▶ cli.run_repl ──▶ Orchestrator.send(text)
                              │
                              ├─ graph.invoke({"messages":[HumanMessage]},
                              │               config={configurable:{thread_id}, recursion_limit})
                              │
                              ▼
                        StateGraph(MessagesState)
                START ─▶ orchestrator ─▶ END
                           │  build_prompt(state.messages, system_prompt,
                           │              history_limit, context=build_client_context())
                           │  model.invoke(messages)  ← injected BaseChatModel
                           │  tool_calls? ─▶ tools (ToolNode) ─▶ orchestrator
                           └─ return {"messages": [AIMessage]}
                              │
                              ▼
                      SqliteSaver checkpoint (thread_id)
                              │
                              ▼
                        extract_text ──▶ stdout
```

**Model construction path**

```
Settings(provider, model, temperature)
   │
   ▼
models.create_chat_model
   │  get_connector(settings.provider)          # registry lookup, case-insensitive
   ▼
LLMConnector (OllamaConnector by default)
   │  reads OLLAMA_HOST → validated base_url
   │  lazy import of langchain_ollama.ChatOllama
   ▼
ChatOllama(model=HARNESS_MODEL, base_url=OLLAMA_HOST[, temperature=HARNESS_TEMPERATURE])
   │
   ▼
BaseChatModel  ──▶ Orchestrator (graph never sees provider details)
```

**Data/control-flow decisions**

- *One node.* Keeping a single node means the model is called in exactly one
  place; adding tools later means adding a node plus a conditional edge, not
  refactoring the CLI.
- *Memory inside the graph.* The CLI holds no message list; the checkpointer is
  the single source of truth, so a future durable checkpointer is a one-line
  change in `Orchestrator._build_graph`.
- *Model injection.* `Orchestrator(model, ...)` is the seam used by tests and
  by `cli._build_orchestrator(settings)` in production.
- *Provider isolation.* Only `harness.connectors` imports a provider SDK, and it
  does so lazily inside the connector. Everything above the factory depends on
  `BaseChatModel`, so a new provider is a class plus a registry entry.
- *Registry over conditionals.* Provider selection is a dict lookup keyed by
  `HARNESS_PROVIDER`; unknown names fail with the list of registered providers
  instead of an `if/elif` chain.
- *Fresh connector per build.* Connectors are instantiated in `get_connector`,
  so `OLLAMA_HOST` is read when the model is created (not cached at import) and
  invalid endpoints fail fast.
- *Config is read once* at startup; runtime changes require a restart
  (predictable, no partial reconfiguration).
- *Client context is per call, never state.* `build_client_context` runs inside
  the orchestrator node and in each subagent delegation, so tool-loop iterations
  and delegations see current values; nothing it produces is returned in the
  node's state update, keeping checkpoints free of machine and time details.
  Deterministic tests inject `now`, `workdir` and `environ`.
- *Tools are allowlisted, not ambient.* Configuration validates tool names and
  roots at startup, tool construction happens once per process, and a tool can
  only receive paths through the shared `FileSystemPolicy`. Adding a capability
  is a registration plus a YAML entry, never a graph change.
- *Destructive means approved.* The approval callable is a constructor argument
  with a deny-by-default value, so the safe behaviour is the one you get by
  forgetting to wire it.

**Failure handling and retries**

- Configuration errors fail fast before model construction (exit 2).
- Model initialization errors (unknown provider, invalid `OLLAMA_HOST`, missing
  SDK) fail fast (exit 2) with a sanitized one-line message.
- Per-turn failures in the REPL are logged, reported on stderr, and the loop
  continues with history intact (exit 0 at the end). One-shot failures exit 1.
- `recursion_limit` bounds runaway graph execution; a `GraphRecursionError`
  is treated like any other turn failure.
- No automatic retries: provider SDKs already implement retry/backoff for
  transient errors, and the harness must not mask quota or auth failures.

**Security model and access control**

- Single-user local CLI; no authorization layer exists or is needed.
- The harness never reads credential variables itself; provider SDKs do.
- `OLLAMA_HOST` is validated as an `http(s)` URL and logged only at `DEBUG`; an
  invalid value is reported without echoing the value.
- Log redaction is defence in depth: it masks the values of secret-looking
  environment variables in messages and tracebacks, and the CLI truncates
  errors to 300 characters.
- Untrusted input is limited to CLI arguments, stdin lines and provider
  environment variables; all are validated (non-empty prompt, bounded error
  rendering, URL/host shape) and never interpreted as code.
- Tool paths are untrusted model input: they are validated against
  `filesystem.allowed_roots` using both lexical and canonical forms, `..`
  segments are rejected, and symlinks cannot escape a root. An allowlisted root
  cannot be deleted, and an empty root policy denies every filesystem call.
- Destructive tools are gated by an explicit approval callable. The default
  `deny_all` means an unwired CLI cannot delete data; a policy that raises is
  treated as a denial, never an approval.
- Tool audit records never include file contents and pass paths/details through
  the credential redaction filter with a 200-character cap.
- New tools must be registered in code before an agent YAML can name them, so a
  prompt or model cannot introduce an unknown capability.

**Observability**

- Loggers: `harness.cli`, `harness.models`, `harness.connectors`, `harness.agent`,
  `harness.tools.audit`.
- INFO: session start/end, model initialization (provider + model name),
  conversation reset, one `tool=<name> action=<verb> outcome=<outcome> path=<path>`
  record per tool call.
- DEBUG: message counts per request, turn completion, full tracebacks.
- Exit codes are the machine-readable signal: `0` ok, `1` failed turn,
  `2` configuration/initialization error.
- No metrics or tracing backends are wired; `BaseChatModel` callbacks can be
  passed through the injected model when needed.

**Tool layer (section 8)**

Tools use namespaced identifiers such as `os.read` and `web.search`. A
registration provides a `ToolDefinition`, a factory, and policy metadata.
Agents opt in through a YAML `tools` allowlist; unknown names fail
configuration loading and agents without the field receive no system tools.

The initial filesystem tools are `os.read`, `os.write`, and `os.delete`.
`filesystem.allowed_roots` is required for these tools. Paths are canonicalized
and checked for traversal and symlink escapes. `os.read` reads a file by default
and, with `mode="list"`, returns a sorted, kind-tagged directory listing that
reports symlinks without following them. `os.delete` supports recursive
directory removal, but destructive calls require a host approval policy and
default to denial. Each call emits a redacted audit event.

New domains can be added by implementing and registering a factory without
changing the agent graph or CLI. Domain-specific restrictions belong in the
tool implementation and shared runtime context.

## 9. Data Model

**In-memory graph state (LangGraph `MessagesState`)**

| Field | Type | Notes |
| --- | --- | --- |
| `messages` | `list[AnyMessage]` | Reducer `add_messages`; append-only per thread, holds `HumanMessage`/`AIMessage`/`SystemMessage` |

**Checkpoint storage (SqliteSaver)**

| Aspect | Decision |
| --- | --- |
| Key | `configurable.thread_id`, generated as `session-<uuid4 hex>` |
| Lifetime | Process lifetime; discarded on exit |
| Value | Serialized graph state per thread, one checkpoint per super-step |
| Concurrency | Single process, sequential turns; no locking required |
| Retention | Unbounded per thread; bounded only by conversation length and `/reset` |
| Migration/versioning | None; state is not persisted, so no schema evolution is needed |

**Settings entity (`Settings`, frozen dataclass)**

| Field | Type | Default | Constraint |
| --- | --- | --- | --- |
| `provider` | `str` | `ollama` | `[a-z][a-z0-9_-]*`, must be registered |
| `model` | `str` | `qwen3:8b` | non-empty, no whitespace, provider-defined (tags allowed) |
| `temperature` | `float \| None` | `None` (provider default) | `0.0 ≤ x ≤ 2.0` |
| `system_prompt` | `str` | built-in orchestrator prompt | may be empty |
| `log_level` | `str` | `INFO` | one of DEBUG/INFO/WARNING/ERROR/CRITICAL |
| `history_limit` | `int` | `40` | `≥ 0`, `0` = unlimited |
| `recursion_limit` | `int` | `25` | `≥ 2` |

`qwen3:8b` is only the documented fallback: the model is always operator
selectable through `HARNESS_MODEL`, and no connector hardcodes a model.

**Connector registry entry**

| Aspect | Decision |
| --- | --- |
| Key | lowercased connector `name` (`ollama`) |
| Value | connector class (instantiated per model build) |
| Registration | `@register_connector` decorator at module import |
| Duplicate names | last registration wins (no error, keeps startup simple) |
| Unknown key | `UnknownProviderError` naming the requested and available providers |

**Tool definition and registration**

| Aspect | Decision |
| --- | --- |
| Identity | namespaced `name` (for example `os.read`), static `description` |
| Flags | `destructive`, `requires_approval`, `requires_filesystem` |
| Registry key | exact `name`, duplicate registration raises `ValueError` |
| Built-ins | `os.read`, `os.write`, `os.delete`, registered lazily on first registry use |
| Unknown key | `UnknownToolError` naming the requested and available tools |
| Construction | factory receives `ToolContext` and returns a `BaseTool` whose name matches the definition |

**Agent tool configuration**

| Field | Type | Default | Constraint |
| --- | --- | --- | --- |
| `tools` | `tuple[str, ...]` | `()` | each name registered; de-duplicated; filesystem tools need roots |
| `filesystem.allowed_roots` | `tuple[str, ...]` | `()` | non-empty strings; resolved to absolute canonical roots; `..` rejected in tool paths |

**Audit event**

| Field | Type | Notes |
| --- | --- | --- |
| `tool` | `str` | tool name such as `os.delete` |
| `action` | `str` | `read`, `list`, `write`, `delete` |
| `outcome` | `str` | `succeeded`, `failed` or `denied` |
| `path` | `str` | requested path, credential-redacted and length-bounded |
| `detail` | `str` | size/count or sanitized error, redacted and capped at 200 characters |
| `timestamp` | `str` | UTC ISO 8601, seconds precision |

**Message windowing rule.** Given state `M` and limit `N > 0`: if
`len(M) > N`, take `M[-N:]`, then drop leading messages up to and including the
first non-`HumanMessage` prefix so the window starts at a human message.

## 10. APIs / Interfaces / Contracts

### 10.1 CLI contract

```
harness [--prompt TEXT] [--version]
python -m harness [--prompt TEXT] [--version]
```

| Flag | Behaviour |
| --- | --- |
| `-p`, `--prompt TEXT` | One-shot mode; prints reply to stdout |
| `--version` | Prints `harness <version>` to stdout, exit 0 |
| *(none)* | Interactive REPL on stdin/stdout |

Exit codes: `0` success, `1` failed one-shot turn (or empty prompt), `2`
configuration or model-initialization error, `130` interrupted by `Ctrl-C`.

### 10.2 Environment contract

| Variable | Default | Validation |
| --- | --- | --- |
| `HARNESS_PROVIDER` | `ollama` | lowercase identifier `[a-z][a-z0-9_-]*`, must be registered |
| `HARNESS_MODEL` | `qwen3:8b` | non-empty string without whitespace |
| `HARNESS_TEMPERATURE` | unset | float in `[0.0, 2.0]` |
| `HARNESS_SYSTEM_PROMPT` | built-in prompt | any string |
| `HARNESS_LOG_LEVEL` | `INFO` | case-insensitive enum |
| `HARNESS_HISTORY_LIMIT` | `40` | integer `≥ 0` |
| `HARNESS_RECURSION_LIMIT` | `25` | integer `≥ 2` |
| `OLLAMA_HOST` | `http://localhost:11434` | `http(s)` URL with a host (Ollama connector only) |

Empty/whitespace values are treated as unset.

### 10.3 Python interfaces

```python
class ConfigurationError(ValueError): ...

@dataclass(frozen=True, slots=True)
class Settings:
    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    temperature: float | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    log_level: str = DEFAULT_LOG_LEVEL
    history_limit: int = DEFAULT_HISTORY_LIMIT
    recursion_limit: int = DEFAULT_RECURSION_LIMIT

def load_settings(environ: Mapping[str, str] | None = None) -> Settings: ...

# harness.connectors
class UnknownProviderError(ValueError): ...

class LLMConnector(ABC):
    name: ClassVar[str]

    @abstractmethod
    def create_chat_model(self, model: str, *,
                          temperature: float | None = None) -> BaseChatModel: ...

def register_connector(connector: type[LLMConnector]) -> type[LLMConnector]: ...
def available_providers() -> tuple[str, ...]: ...
def get_connector(provider: str) -> LLMConnector: ...

@register_connector
class OllamaConnector(LLMConnector):
    name = "ollama"

    def __init__(self, host: str | None = None) -> None: ...   # OLLAMA_HOST
    @property
    def host(self) -> str: ...
    def create_chat_model(self, model: str, *,
                          temperature: float | None = None) -> BaseChatModel: ...

# harness.models
def create_chat_model(settings: Settings) -> BaseChatModel: ...

# harness.context
CONTEXT_HEADER: str
USERNAME_ENV_VARS: tuple[str, ...]          # ("USER", "USERNAME")
def resolve_username(environ: Mapping[str, str] | None = None) -> str | None: ...
def build_client_context(*, workdir: str | os.PathLike[str] | None = None,
                         now: datetime | None = None,
                         environ: Mapping[str, str] | None = None) -> str: ...

# harness.tools
class ToolError(ValueError): ...
class UnknownToolError(ToolError): ...
class ToolDeniedError(ToolError): ...
class PathPolicyError(ToolError): ...

@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    destructive: bool = False
    requires_approval: bool = False
    requires_filesystem: bool = False

@dataclass(frozen=True, slots=True)
class ToolInvocation:
    tool: str
    arguments: Mapping[str, object] = ...
    destructive: bool = False
    reason: str = ""

ApprovalPolicy = Callable[[ToolInvocation], bool]
def deny_all(invocation: ToolInvocation) -> bool: ...
def approve_all(invocation: ToolInvocation) -> bool: ...
def require_approval(policy: ApprovalPolicy | None,
                     invocation: ToolInvocation) -> None: ...

@dataclass(frozen=True, slots=True, init=False)
class FileSystemPolicy:
    roots: tuple[Path, ...]
    root_lexicals: tuple[Path, ...]
    base_dir: Path
    def __init__(self, allowed_roots: Sequence[str | Path] = (), *,
                 base_dir: str | Path | None = None) -> None: ...
    def resolve(self, path: str | Path) -> ResolvedPath: ...
    def ensure_deletable(self, resolved: ResolvedPath) -> None: ...

@dataclass(frozen=True, slots=True)
class ToolContext:
    policy: FileSystemPolicy = ...
    audit: AuditLog = ...
    approval: ApprovalPolicy = deny_all

def register_tool(definition: ToolDefinition) -> Callable[[ToolFactory], ToolFactory]: ...
def available_tools() -> tuple[str, ...]: ...
def get_tool_definition(name: str) -> ToolDefinition: ...
def build_tool(name: str, context: ToolContext) -> BaseTool: ...
def build_tools(names: Iterable[str], context: ToolContext) -> tuple[BaseTool, ...]: ...
def build_agent_tools(tool_names: Sequence[str], *, allowed_roots: Sequence[str | Path] = (),
                      approval: ApprovalPolicy = deny_all, audit: AuditLog | None = None,
                      base_dir: str | Path | None = None) -> tuple[BaseTool, ...]: ...

class AuditLog:
    events: list[AuditEvent]
    def record(self, *, tool: str, action: str, outcome: str,
               path: str = "", detail: str = "") -> AuditEvent: ...

def build_prompt(messages: Sequence[AnyMessage], *, system_prompt: str = "",
                 history_limit: int = 0, context: str | None = None) -> list[AnyMessage]: ...
def extract_text(message: AnyMessage) -> str: ...

class Orchestrator:
    def __init__(self, model: BaseChatModel, *, system_prompt: str = "",
                 history_limit: int = 0, recursion_limit: int = 25,
                 agent_name: str = "orchestrator",
                 subagents: Sequence[str] = (),
                 tools: Sequence[BaseTool] = ()) -> None: ...
    @property
    def thread_id(self) -> str: ...
    @property
    def tools(self) -> tuple[BaseTool, ...]: ...
    def send(self, text: str) -> str: ...
    def reset(self) -> None: ...

def main(argv: Sequence[str] | None = None, *,
         orchestrator: Orchestrator | None = None) -> int: ...
def run_once(orchestrator: Orchestrator, prompt: str) -> int: ...
def run_repl(orchestrator: Orchestrator, *, stdin: TextIO | None = None,
             stdout: TextIO | None = None, stderr: TextIO | None = None) -> int: ...

def configure_logging(level: str = "INFO") -> None: ...
def redact(text: str, secrets: Iterable[str] | None = None) -> str: ...
def collect_secrets(environ: Mapping[str, str] | None = None) -> set[str]: ...
```

**Error strings (stable contract)**

| Condition | Stream | Format |
| --- | --- | --- |
| Invalid configuration | stderr | `configuration error: <message>` |
| Model init failure (unknown provider, bad `OLLAMA_HOST`, missing SDK) | stderr | `model initialization failed: <message>` |
| Failed turn (REPL) | stderr | `error: <message>` |
| Failed turn (one-shot) | stderr | `request failed: <message>` |

Messages are redacted and truncated to 300 characters. The unknown-provider
message reads `unknown LLM provider '<name>'; available providers: <list>` and
never includes other configuration values.

**Timeout/retry behaviour.** None at the harness layer; provider SDK defaults
apply (the Ollama client retries transport errors). The REPL never retries
automatically — the user can resend the message.

## 11. Execution Flow

**Primary flow — interactive session**

1. `main()` parses argv, loads and validates `Settings` (including the provider
   identifier and model name).
2. `configure_logging(level)` installs the stderr handler plus `RedactionFilter`.
3. `create_chat_model(settings)` looks up `settings.provider` in the registry,
   instantiates the connector, lets it read provider environment (for example
   `OLLAMA_HOST`) and builds the `BaseChatModel`; `Orchestrator` compiles the
   graph with `SqliteSaver` and a fresh `thread_id`.
4. `run_repl()` logs session start; if stdin is a TTY it prints the banner.
5. For each line: EOF → exit 0; blank → skip; exit/quit command → exit 0;
   `/reset` → new `thread_id`; `/help` → print commands; otherwise →
   `Orchestrator.send(text)`.
6. `send()` invokes the graph with the new `HumanMessage`; the node builds the
   prompt (system message + freshly generated client context + windowed
   history), calls the model, appends the reply, and the checkpointer stores the
   new state. A reply with tool calls is routed to the `tools` node and back to
   `orchestrator` until the model answers; every model call regenerates the
   context.
7. The reply text is written to stdout; the loop continues.

**Alternative flow — one-shot mode**

1. Steps 1–3 as above.
2. `run_once()` rejects an empty prompt (exit 1) or sends one turn and prints
   the reply (exit 0). Process exits; memory is discarded.

**Error flows**

1. Invalid env value → `ConfigurationError` → `configuration error: ...`,
   exit 2, no model constructed.
2. Unknown provider, invalid `OLLAMA_HOST`, or missing provider package →
   exception during `create_chat_model` → `model initialization failed: ...`,
   exit 2.
3. Ollama server unreachable or model not pulled → the client raises during
   `invoke`, handled as (4)/(5) below.
4. Model raises mid-turn in the REPL → traceback logged at DEBUG, `error: ...`
   on stderr, history preserved, loop continues.
5. Model raises in one-shot mode → `request failed: ...`, exit 1.
6. `recursion_limit` exceeded → `GraphRecursionError`, handled as (4)/(5).
7. `Ctrl-C` during a session → `KeyboardInterrupt` escapes the loop, `main`
   logs the interruption, writes a newline to stderr and returns 130.

**Edge cases**

- Whitespace-only prompt → treated as empty (skipped in REPL, exit 1 in
  one-shot mode).
- Command typed with mixed case or padding → still recognised.
- A message whose text is exactly `reset`/`help` is treated as a command; the
  documented workaround is `/reset`/`/help` semantics being identical, so users
  avoid bare words for content.
- Model returns empty text → REPL prints `(empty reply)`.
- Model returns block content (multimodal) → only `text` blocks are printed.
- History longer than the limit → window advanced to a human message.
- Non-TTY stdin → prompts and banner suppressed, replies printed bare, so
  `echo "hi" | harness` yields exactly one line on stdout.
- Two turns in a row with the same text → distinct messages (unique ids), no
  deduplication.
- A tool path with `..`, an absolute outside path, a symlink escaping a root or
  a missing path → a tool error (audited as `failed`, or `denied` for approval)
  is returned as a `ToolMessage`; the conversation continues.
- A delete without an approval policy, or with one that returns false or raises →
  `ToolDeniedError`; the target is untouched and the outcome is audited as
  `denied`.
- An agent with an empty `tools` list → the graph keeps the single-node shape and
  never binds tools.

## 12. Rollout Plan

**Deployment strategy.** Source distribution of a library/CLI: publish the
package internally or install from the repository (`uv sync`, `pip install -e .`).
No long-running service, so no canary or blue/green step is required.

**Stages**

1. *Preparation*: verify Python ≥ 3.11, `uv sync` succeeds, `uv run pytest`
   green, `uv run ruff check .` clean.
2. *Local adoption*: developers start Ollama, `ollama pull qwen3:8b` (or their
   preferred model), and run `uv run python -m harness` with `HARNESS_MODEL`
   and, if needed, `OLLAMA_HOST` set.
3. *Promotion*: pin the repository tag; environments differ only by
   `HARNESS_*`/`OLLAMA_HOST` values and provider credentials.

**Feature flags.** None required. `HARNESS_PROVIDER` selects the connector and
`HARNESS_MODEL` the model, so provider changes are configuration-only;
`HARNESS_SYSTEM_PROMPT` can be used to soften or tighten behaviour without a
code change.

**Migrations and backfill.** None: no persisted state, no schema, no data.

**Rollback.** Revert to the previous tag and reinstall
(`uv sync --frozen` on the prior lockfile). Since conversations are in-memory,
no data reconciliation is needed.

**Validation after rollout.** `harness --version`, one successful interactive
turn against Ollama, `/reset` behaviour, `--prompt` one-shot output, a
deliberate bad `HARNESS_TEMPERATURE` to confirm exit code 2 with a sanitized
message, `HARNESS_PROVIDER=nope` to confirm the unknown-provider message, and an
agent with `tools: [os.read]` to confirm a relative path inside its root is read
while `../` and a delete without an approver are refused.

## 13. Testing Strategy

**Unit**

- `tests/test_config.py` — defaults, env overrides, blank handling,
  `HISTORY_LIMIT=0`, provider identifier/model validation (whitespace, tags with
  `:`), and one test per validation branch (non-numeric, out-of-range, unknown
  log level, negative limit, recursion limit < 2, invalid provider).
- `tests/test_connectors.py` — Ollama is the default registered provider,
  case-insensitive lookup, unknown provider error contents, `OLLAMA_HOST`
  default/override/blank fallback/invalid values, per-build host resolution,
  model/base_url/temperature kwargs passed to a fake `ChatOllama`, factory
  delegation to a stub connector, and the `BaseChatModel` type guard. All of it
  uses monkeypatched fakes: no Ollama server and no network calls.
- `tests/test_logging_setup.py` — secret collection by name hint and minimum
  length, `redact()` behaviour (including longest-match precedence), filter
  redaction of message args and `exc_text`.
- `tests/test_agent.py` — `build_prompt` (system prompt, unlimited window,
  human-boundary trimming), `extract_text` (string and block content),
  single-turn reply, cross-turn history accumulation, `/reset` isolation,
  history-limit application, model error propagation.
- `tests/test_context.py` — client context contents (workdir, UTC timestamp,
  `USER`/`USERNAME` precedence, omission when unavailable), default cwd
  resolution, per-call freshness across tool loops, absence from graph state,
  and the subagent delegation path.
- `tests/test_agent_config.py` — agent/subagent loading, reference and cycle
  validation, delegation tools.
- `tests/test_tools_registry.py` — built-in registration, definitions, unknown
  tool errors, custom decorator registration, name-mismatch rejection,
  `os.read` mode schema (text/list, `max_entries`), `build_agent_tools` default
  denial.
- `tests/test_tools_policy.py` — relative/absolute resolution, root containment,
  traversal and symlink escape rejection, empty-policy fail-closed behaviour,
  root-deletion guard, `deny_all`/`approve_all` and `require_approval` branches.
- `tests/test_os_tools.py` — read/write/delete success paths, missing files,
  directories, binary/oversized reads, `max_bytes` validation, parent creation,
  recursive delete, root/symlink safeguards and audit outcomes, plus `os.read`
  listing: sorted kinds and sizes, header/truncation with `max_entries`, empty
  directories, symlink targets reported but not followed, symlinked-directory
  escapes rejected, non-directory and out-of-root targets, unknown `mode` and
  approval-free listing.
- `tests/test_tool_approval.py` — default deny, structured invocation contents,
  explicit grant, denying and raising approvers, reads bypassing approval.
- `tests/test_tools_config.py` — tool allowlists, filesystem roots, unknown
  tools, malformed fields, roots required for `os.*`, default empty allowlists.

**Integration**

- `tests/test_cli.py` drives `run_repl` and `run_once` with `io.StringIO`
  streams and the fake model: reply printing, `exit`/`quit`/`EXIT`/`/quit`/`:q`,
  EOF, blank lines, `/help`, `/reset`, error reporting and continuation,
  secret redaction in error output.
- `main()` is exercised through the `orchestrator` test seam for both modes, and
  without it to assert exit code 2 on an unknown provider, a failing model
  factory (missing SDK) and invalid configuration; `--version` is asserted via
  `SystemExit`.
- `tests/test_tool_injection.py` drives the compiled graph with a scripted fake
  model: a tool call executes `os.read`, the `ToolMessage` carries the file
  content, audit records the outcome, `_build_orchestrator` injects configured
  tools plus delegation tools, the default approval denies deletion, an explicit
  approver allows it, and `main()` wires allowlisted tools from the selected
  YAML agent end to end.

**Contract**

- Env var names, CLI flags, exit codes and error string prefixes are asserted
  by the tests above; changes to them are breaking changes.

**End-to-end / smoke**

- Manual smoke: `uv run python -m harness --version`, a piped session
  (`printf 'hi\nexit\n' | uv run python -m harness`), and a real Ollama session
  when a server is available. Automated coverage stops at the process boundary
  to keep the suite offline.

**Performance / data validation**

- Not applicable at this scale; the suite asserts the absence of network usage
  implicitly by using only `FakeChatModel`, a fake `ChatOllama` and cleared
  provider environment variables.

**Environment isolation**

- `tests/conftest.py` autouse fixture deletes all `HARNESS_*` variables plus
  provider credential and endpoint variables (`OPENAI_API_KEY`, ...,
  `OLLAMA_HOST`) before each test, so ambient configuration cannot change
  results.

**Out of scope**

- Live provider calls, latency benchmarks, fuzzing of the REPL, and UI tests.

## 14. Acceptance Criteria

1. `uv sync` succeeds on a clean checkout with Python 3.11+ and produces a
   working editable install.
2. `uv run pytest` passes with zero failures, zero network access and no
   provider API key present.
3. `uv run ruff check .` and `uv run ruff format --check .` report no issues.
4. `python -m harness --version` prints `harness 0.1.0` and exits 0.
5. In an interactive TTY session against Ollama, a message produces one reply,
   and `exit`, `quit`, `:q`, `/exit`, `/quit` and `Ctrl-D` each end the session
   with exit code 0.
6. Blank lines produce no model request; `/reset` produces no model request and
   clears history for the next turn; `/help` lists `/reset`.
7. `printf 'hi\nexit\n' | python -m harness` with Ollama running prints exactly
   one reply line and exits 0.
8. `HARNESS_TEMPERATURE=hot python -m harness` prints
   `configuration error: HARNESS_TEMPERATURE must be a number` on stderr and
   exits 2.
9. `HARNESS_PROVIDER=nope python -m harness --prompt hi` prints a sanitized
   `model initialization failed: unknown LLM provider 'nope'; available
   providers: ollama` line on stderr, prints nothing on stdout, and exits 2.
10. A model exception during a REPL turn prints `error: ...` on stderr, keeps
    the session alive, and any known secret value appears as `***`.
11. `Orchestrator.send` for turn *n* passes the previous turns' messages plus
    the new human message to the model (asserted through `FakeChatModel.calls`).
12. With `HARNESS_HISTORY_LIMIT=N`, requests never contain more than *N*
    history messages and never start with a non-human message.
13. `HARNESS_MODEL=qwen3:8b HARNESS_PROVIDER=ollama` builds `ChatOllama` with
    `model="qwen3:8b"` and `base_url=OLLAMA_HOST` (asserted against a fake SDK,
    no server involved).
14. `README.md` documents setup, configuration, providers/connectors, tools,
    usage, testing and architecture; `docs/technical-spec.md` contains frontmatter
    with only `name` and `description` followed by the 19 required sections in
    order.
15. An agent YAML with `tools: [os.read]` and `filesystem.allowed_roots` builds
    an orchestrator whose `tools` include `os.read`; omitting both fields yields
    no tools.
16. An unknown tool name fails catalog loading with a sanitized
    `ConfigurationError` naming available tools, and the CLI exits 2.
17. Paths outside a root, `..` traversal, symlink escapes and deletion of a root
    are rejected; file contents are never logged.
18. `os.read` with `mode=list` returns a sorted, kind-tagged listing of a
    directory inside the roots, truncates at `max_entries`, reports symlinks
    without following them and rejects non-directory or out-of-root targets;
    `mode=text` (default) still returns file contents and still rejects
    directories.
19. `os.delete` without an injected approver raises `ToolDeniedError` and leaves
    the target untouched; an approving callable removes it.
20. Tool outcomes appear in `AuditLog.events` as `succeeded`, `failed` or
    `denied`, with redacted path/detail values.
21. `uv run pytest` covers registry, config, path policy, read/write/delete/listing,
    approval and injection offline, and the full suite still passes with agents
    that declare no tools.
22. Every model request carries exactly one freshly generated client-context
    `SystemMessage` (workdir, UTC timestamp, optional username) on both the
    orchestrator path — including each tool-loop iteration — and the subagent
    delegation path, and the context never appears in graph state.

## 15. Risks and Mitigations

| Risk | Impact | Likelihood | Mitigation |
| --- | --- | --- | --- |
| Ollama not running or model not pulled, first run fails | Medium — poor first impression | High | README documents `ollama pull` and `OLLAMA_HOST`; per-turn failures are reported as `error: ...` and the REPL stays alive |
| Provider SDK missing (custom connector) | Medium — poor first impression | Low | Lazy SDK import inside the connector turns it into a sanitized `model initialization failed: ...` (exit 2); `langchain-ollama` ships as a dependency |
| Unknown `HARNESS_PROVIDER` after a typo | Low — confusing startup failure | Medium | `UnknownProviderError` lists registered providers; covered by tests and acceptance criterion 9 |
| Provider error text embeds credentials in logs | High — credential leak | Low | `RedactionFilter` on every record plus CLI-level `redact()` and 300-char truncation; tracebacks only at DEBUG |
| Unbounded history inflates cost/latency | Medium | Medium | `HARNESS_HISTORY_LIMIT` window with human-boundary alignment; documented |
| Runaway graph execution | Medium | Low | `HARNESS_RECURSION_LIMIT` (validated ≥ 2) and `GraphRecursionError` handled as a turn failure |
| In-memory history lost on restart | Low — expected for a harness | High | Documented limitation; durable checkpointer documented as the extension path |
| Upstream API drift (LangGraph/LangChain 1.x) | Medium | Medium | Version bounds `>=1.0,<2.0`; `uv.lock` committed for reproducibility |
| Command words colliding with chat content (`reset`, `help`) | Low | Low | Slash-prefixed aliases are canonical; `/help` documents the exact set |
| Filesystem tool escapes an allowed root via `..` or symlink | High — data exposure or loss | Low | Lexical + canonical containment checks, `..` rejection, root-deletion guard, listing that reports symlinks instead of following them, and tests for traversal and symlink escapes |
| Huge directory makes a listing expensive | Low — latency/memory | Low | Entries are capped by `max_entries` (default 1000) with an explicit truncation header; symlink targets are read but never expanded |
| Destructive tool runs without human consent | High — data loss | Low | `ApprovalPolicy` is explicit and defaults to `deny_all`; raising policies fail closed; tests assert default denial |
| Tool errors or paths leak secrets into logs | Medium — credential leak | Low | Audit paths/details pass through `redact()` and are capped at 200 characters; file contents are never audited |
| Reviewing tool outcomes is impossible after an incident | Medium — weak forensics | Medium | `AuditLog.events` keeps structured outcomes and the `harness.tools.audit` logger emits them; export/persistence remains follow-up work |
| Registered tool behaves outside its declared policy | Medium — confused capability | Low | Factories receive the shared `ToolContext`; path access goes through `FileSystemPolicy`, and the registry checks definition/factory name agreement |
| Tests silently calling a real provider | High — flaky/leaky CI | Low | Only `FakeChatModel` is used; autouse fixture clears `HARNESS_*` and credential variables |
| Terminal-encoding issues on non-UTF-8 consoles | Low | Low | Output is plain text; no colour or box drawing |
| Client context discloses the local path and username to the provider | Medium — privacy | High (by design) | The block is documented in README/spec; it is advisory only and never used for authorization, and no other machine details are collected |
| Over-engineering creep into the "minimal" harness | Medium — slows adoption | Medium | Non-goals fixed in section 3; one node, one connector, one tool registry, no abstractions without tests |

## 16. Open Questions

1. Should a durable checkpointer (SQLite) be the default once a persistence
   requirement appears, and what retention window should it use?
2. Should `HARNESS_HISTORY_LIMIT` become a token budget instead of a message
   count, and if so which tokenizer is authoritative per provider?
3. Should the REPL gain a `/history` command to inspect the current thread, and
   should it redact message content?
4. Is a streaming mode required for perceived latency, and does it belong in
   the CLI or a future HTTP surface?
5. Should provider retries be configurable at the harness layer
   (`HARNESS_MAX_RETRIES`) or stay entirely with the SDK defaults?
6. Should command words be configurable to avoid collisions with legitimate
   user messages containing "reset" or "help"?
7. Which CI provider and Python matrix should be adopted when the repository
   gains automation, and is a lockfile-only install (`uv sync --frozen`)
   required for release builds?
8. Should additional connectors (OpenAI, Anthropic, Bedrock) ship in-tree, and
   should provider SDKs become optional extras (`harness[openai]`) instead of a
   single bundled provider?
9. Should `OLLAMA_HOST` be promoted into `Settings` (validated with the rest of
   the configuration) once a second connector needs an endpoint, and how should
   per-connector variables be namespaced?
10. Should the CLI provide an interactive approval prompt (or an env-gated
    `approve_all`) for single-user local use, and how should approvals be
    recorded?
11. Should tool audit events be persisted (JSONL/SQLite) and rotated, and what
    retention window is appropriate for filesystem operations?
12. Should `filesystem.allowed_roots` support per-tool roots (for example a
    read-only root and a writable root) instead of one allowlist per agent?
13. Should directory listing stay a `mode` of `os.read` or become a dedicated
    `os.list` tool (with recursive and depth options) once recursive traversal
    or glob patterns are required?

## 17. Implementation Plan

**Phase 0 — Preparation (complete)**

- Confirm Python/uv availability; create `pyproject.toml` with hatchling,
  dependency groups, ruff and pytest configuration; add `.gitignore`.

**Phase 1 — Core runtime (complete)**

- `config.py`: `Settings`, `load_settings`, `ConfigurationError`, validation.
- `logging_setup.py`: `configure_logging`, `RedactionFilter`, `redact`,
  `collect_secrets`.
- `connectors.py`: `LLMConnector`, registry, `OllamaConnector` (default).
- `models.py`: `create_chat_model` over the connector registry.
- `agent.py`: `build_prompt`, `extract_text`, `Orchestrator` with
  `StateGraph(MessagesState)`, single `orchestrator` node, `SqliteSaver`.
- `cli.py` and `__main__.py`: argparse, REPL, one-shot mode, exit codes.

**Phase 2 — Tests (complete)**

- `tests/fake_model.py` and `tests/conftest.py` for offline, isolated runs.
- Unit tests for config, connectors, logging, agent; integration tests for CLI
  flows.

**Phase 3 — Documentation (complete)**

- `README.md` (setup, configuration, providers, usage, testing, architecture,
  limitations), `docs/technical-spec.md`, `.env.example`.

**Phase 4 — Verification (complete)**

- `uv sync`; `uv run pytest`; `uv run ruff check .`; `uv run ruff format --check .`;
  manual smoke of `--version`, piped session and a TTY session.

**Phase 5 — Connector layer (complete)**

- Added `connectors.py` (contract, registry, Ollama connector), moved provider
  selection to `HARNESS_PROVIDER`, default provider Ollama, `OLLAMA_HOST`
  handling, `langchain-ollama` dependency, `tests/test_connectors.py`, and
  documentation updates.

**Phase 6 — Post-deployment (follow-up, not implemented)**

- Add CI (ruff + pytest on a Python 3.11/3.12 matrix), optional
  `langgraph-checkpoint-sqlite` persistence, and streaming output.

**Phase 7 — Extensible tool layer (complete)**

- Added `harness.tools` (`definitions`, `registry`, `policy`, `audit`,
  `os_tools`): tool metadata and errors, registry and `ToolContext`, filesystem
  root policy with default-deny `ApprovalPolicy`, redacted audit trail, and
  `os.read`/`os.write`/`os.delete` with recursive-delete approval safeguards.
- Extended `agent_config` with `tools` and `filesystem.allowed_roots`, validated
  against the registry, and wired `cli._build_orchestrator` to inject tools plus
  subagent delegation tools, with `approval`/`audit`/`base_dir` seams.
- Added the `tools` graph node and offline tests for registry, config, path
  policy, read/write/delete, approval and injection; documented the design.

**Phase 8 — Client context (complete)**

- Added `harness.context` (`build_client_context`, `resolve_username`) producing a
  fresh per-call `SystemMessage` with the current working directory, UTC
  timestamp and `USER`/`USERNAME` (omitted when unavailable).
- `build_prompt` accepts `context`; the orchestrator node regenerates it on every
  invocation, including tool-loop iterations, and `subagent_tools` does the same
  per delegation. The generated text is never written to graph state.
- Added `tests/test_context.py` and updated agent tests for the extra system
  message; documented the behaviour in the README and this specification.

**Phase 9 — Directory listing through `os.read` (complete)**

- Added `mode` (`text` | `list`), `max_entries` and `DirectoryEntry` rendering to
  `os.read`; list mode resolves the path through the same `FileSystemPolicy`,
  requires an existing directory, sorts entries, reports `dir`/`file`/`link`/
  `other`, truncates at `max_entries`, never follows symlinks, and audits
  `action="list"` with the entry count.
- Kept text mode as the default for backward compatibility and added the
  `mode='list'` hint to the directory error.
- Extended `tests/test_os_tools.py` (listing, security, limits, errors) and
  `tests/test_tools_registry.py` (tool schema); updated README and this
  specification.

**Dependencies between phases**: 1 depends on 0; 2 depends on 1; 3 depends on
1–2 for accurate content; 4 depends on 1–3; 5 depends on 1–4 (connector layer is
additive to the core runtime); 6 depends on 5; 7 depends on 1–6 (the tool layer
builds on the stable runtime and connector seams); 8 depends on 1 and 7 (it
touches the orchestrator node and the subagent delegation tool); 9 depends on 7
(listing extends the read tool and its policy).

## 18. Suggested Task Breakdown

1. Scaffold `pyproject.toml` (hatchling, uv, ruff, pytest) and `.gitignore`.
2. Implement `harness.config` with `Settings`, `load_settings` and
   `ConfigurationError`.
3. Implement `harness.logging_setup` with redaction filter and configuration.
4. Implement `harness.connectors` with `LLMConnector`, the registry and
   `OllamaConnector` (`OLLAMA_HOST` handling).
5. Implement `harness.models.create_chat_model` over the connector registry with
   optional temperature.
6. Implement `harness.agent.build_prompt` and `extract_text` helpers.
7. Implement `harness.agent.Orchestrator` with the single-node graph and
   in-memory checkpointer.
8. Implement `harness.cli` (`build_parser`, `main`, `run_once`, `run_repl`,
   `_describe`, `_fail`) and `harness.__main__`.
9. Add `tests/fake_model.py` (`FakeChatModel`) and `tests/conftest.py`
   (env isolation, `fake_model` fixture).
10. Add `tests/test_config.py`.
11. Add `tests/test_connectors.py` (provider selection, Ollama host/config,
    unknown provider, fake SDK construction).
12. Add `tests/test_logging_setup.py`.
13. Add `tests/test_agent.py`.
14. Add `tests/test_cli.py`.
15. Write `README.md` with setup, configuration, providers, usage, testing and
    architecture.
16. Write `docs/technical-spec.md` (frontmatter + 19 sections) and
    `.env.example`.
17. Run `uv sync`, `uv run pytest`, `uv run ruff format .`,
    `uv run ruff check .`; smoke-test `--version`, piped and TTY sessions.
18. Record changed files, commands and results in the handoff summary.

## 19. Executive Summary

`harness` is a deliberately small LangGraph CLI: one `StateGraph` with one
`orchestrator` node, an injected chat model, SQLite conversation memory keyed
by thread id, task planning and a loopback dashboard, a pluggable LLM connector
layer (Ollama by default), an extensible
filesystem tool layer with per-agent allowlists, text reads plus symlink-safe
directory listing and default-deny deletion approval, strict
`HARNESS_*`/`OLLAMA_HOST` configuration, sanitized stderr
logging, and an offline test suite built on a fake model and fake provider SDK.
It runs with `python -m harness`, supports one-shot prompts for scripting, and
exits predictably on `exit`, `quit`, EOF, configuration errors (2) and failed
turns (1).

**Why it matters.** It removes the friction of a first LangGraph project while
keeping the decisions that are expensive to change later — model injection,
provider isolation, config validation, redaction, EOF handling, deterministic
tests — already in place. The full runtime path stays small (under 1,500 lines
across focused modules), so any engineer can read it end to end.

**Benefits.** Fast onboarding (offline suite ≈ 0.3 s, no server or API key
needed), no credential leakage in logs, provider selection by configuration
(`HARNESS_PROVIDER` + `HARNESS_MODEL`), safe-by-default filesystem tools behind
explicit YAML allowlists and a deny-by-default approval interface, and clear
extension points for new tools, durable checkpoints, guard nodes and
connectors.

**Main risks.** The suite intentionally stops at the provider boundary, so live
Ollama behaviour is only validated manually; history is lost on restart by
design; and the minimal surface means features such as streaming and
multi-agent routing must be added deliberately rather than assumed. Upstream
framework drift is bounded by version pins and a committed lockfile.
