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

`uv sync` installs the project in editable mode, so `harness` and
`python -m harness` both work from the virtual environment:

```bash
uv run harness --version
uv run python -m harness
```

Without `uv`:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
python -m harness
```

To keep local settings in a file, copy `.env.example` to `.env` and export it
before running; the harness reads the process environment only and never loads
`.env` on its own:

```bash
set -a; . ./.env; set +a
uv run python -m harness
```

## Configuration

Agent definitions and runtime settings are loaded from YAML files in the fixed
`config/agents/` directory. Each file defines one agent or subagent, and agents
reference subagents by name. Invalid YAML, missing references and cycles fail
fast with a sanitized message and exit code `2`.

Use `--agent NAME` to select a definition. Without it, `orchestrator` is used.
Supported fields are `name`, `type`,
`provider`, `model`, `temperature`, `system_prompt`, `log_level`,
`history_limit`, `recursion_limit`, and `subagents`.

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
| `OLLAMA_HOST`            | `http://localhost:11434`      | Ollama base URL, read by the Ollama connector                      |

Provider credentials are **not** harness variables: they come from the provider
SDK's own variables (for example `OPENAI_API_KEY`). The harness never reads,
prints or logs them, and a redaction filter masks their values if they ever
appear in a log record or error message.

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
uv run python -m harness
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
`BaseChatModel` with canned replies, connector tests replace
`langchain_ollama.ChatOllama` with a recording fake, and an autouse fixture
clears `HARNESS_*`, provider credential and `OLLAMA_HOST` variables so ambient
configuration cannot leak into results. `tests/test_connectors.py` covers
provider selection, the `OLLAMA_HOST` default/override/validation path, unknown
providers and model construction; `tests/test_cli.py` covers the interactive
loop (exit/quit/EOF, blank lines, `/reset`, `/help`) and the sanitized error
paths.

## Architecture

```
python -m harness
  └── harness.cli        argparse, REPL, one-shot mode, exit codes, sanitized errors
        ├── harness.agent_config  YAML files → validated agent catalog
        ├── harness.config     legacy environment settings → validated Settings
        ├── harness.logging_setup  stderr logging + credential redaction filter
        ├── harness.models     Settings → connector registry → BaseChatModel
        │     └── harness.connectors  LLMConnector contract, registry, OllamaConnector
        └── harness.agent      Orchestrator: LangGraph StateGraph + checkpointer
                                 START → orchestrator → END
```

- **One node, one responsibility.** `orchestrator` is the only place the model
  is called, so the control flow stays inspectable and easy to test.
- **Injected model.** `Orchestrator` accepts any `BaseChatModel`, which is what
  makes the suite offline and deterministic; it never imports a connector.
- **YAML-defined agents.** Every file in `config/agents/` defines one agent;
  subagent references are resolved and validated before model creation.
- **Subagent tools.** Each referenced subagent is exposed to its parent as a
  `delegate_to_<name>` tool and runs with its own YAML model and prompt.
- **Provider isolation.** Only `harness.connectors` imports a provider SDK, and
  it does so lazily inside the connector; the factory resolves
  `HARNESS_PROVIDER` through the registry and hands back a `BaseChatModel`.
- **Graph-owned memory.** An `InMemorySaver` checkpointer keyed by `thread_id`
  keeps conversation state inside LangGraph; `/reset` rotates the thread id.
- **Bounded prompts.** `build_prompt` applies `HARNESS_HISTORY_LIMIT` and
  advances the window to a human message so the model never receives a
  conversation truncated mid-exchange.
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
  agent.py                orchestrator node, graph, conversation wrapper
tests/
  fake_model.py           offline BaseChatModel implementation
  conftest.py             env isolation and fixtures
  test_agent.py           graph, prompt windowing, conversation memory
  test_cli.py             REPL, commands, error handling, exit codes
  test_config.py          configuration parsing and validation
  test_connectors.py      provider selection, Ollama host/config, model construction
  test_logging_setup.py   redaction behaviour
docs/technical-spec.md    implementation specification
```

## Extending

- **Add a provider:** subclass `LLMConnector`, decorate it with
  `@register_connector`, and select it with `HARNESS_PROVIDER` (see
  [Providers and connectors](#providers-and-connectors)).
- **Add tools:** give the model `bind_tools(...)`, add a `ToolNode` and a
  conditional edge from `orchestrator` back to itself.
- **Add persistence:** swap `InMemorySaver` for a durable checkpointer
  (`langgraph-checkpoint-postgres`, `-sqlite`) in `Orchestrator._build_graph`.
- **Add policy:** add a guard node before `orchestrator` for input validation
  and rate limiting.

## Limitations

- History is in-memory and per-process; nothing survives a restart.
- Ollama is the only bundled connector; other providers need a small connector
  class (no code changes outside `connectors.py`).
- No streaming, tool calling or multi-agent routing yet.
- The redaction filter masks known secret values and secret-looking env vars;
  it is a safety net, not a substitute for never logging payloads.
