"""Command line interface for the harness.

Two entry modes are supported:

* interactive (default) - a small REPL that ends on ``exit``, ``quit`` or EOF;
* one shot (``--prompt``) - a single turn printed to stdout, useful in scripts.

Errors are reported as short sanitized lines on stderr; tracebacks are only
emitted through the logger at ``DEBUG`` level.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from harness import __version__
from harness.agent import Orchestrator
from harness.agent_config import (
    DEFAULT_AGENT_CONFIG_DIR,
    DEFAULT_AGENT_NAME,
    AgentCatalog,
    AgentDefinition,
    load_agent_catalog,
)
from harness.config import ConfigurationError, Settings, load_settings
from harness.logging_setup import configure_logging, redact
from harness.models import create_chat_model
from harness.storage import checkpoint_path
from harness.subagent_tools import build_subagent_tools
from harness.tools import ApprovalPolicy, AuditLog, build_agent_tools, deny_all

logger = logging.getLogger("harness.cli")

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_CONFIG_ERROR = 2
EXIT_INTERRUPTED = 130

EXIT_COMMANDS = frozenset({"exit", "quit", ":q", "/exit", "/quit"})
RESET_COMMANDS = frozenset({"reset", "/reset"})
HELP_COMMANDS = frozenset({"help", "/help"})

PROMPT = "you> "
REPLY_PREFIX = "assistant> "
MAX_ERROR_LENGTH = 300


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness",
        description="Minimal LangGraph harness with one generic orchestrator agent.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        metavar="TEXT",
        help="send a single prompt and print the reply, then exit",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"harness {__version__}",
    )
    parser.add_argument(
        "--agent",
        default=DEFAULT_AGENT_NAME,
        help="name of the agent defined in config/agents/ (default: orchestrator)",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="serve the local read-only task dashboard and exit on Ctrl-C",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8765,
        help="localhost dashboard port (default: 8765)",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, orchestrator: Orchestrator | None = None) -> int:
    """CLI entry point.

    ``orchestrator`` is a test seam: production callers leave it as ``None`` so
    the model is built from the environment, while tests inject a fake-backed
    orchestrator and never touch a provider.
    """

    args = build_parser().parse_args(argv)

    try:
        environment_settings = load_settings()
        catalog = load_agent_catalog(agent_config_dir())
        definition = catalog.get(args.agent)
        settings = (
            environment_settings
            if any(key.startswith("HARNESS_") for key in os.environ)
            else definition.settings()
        )
    except ConfigurationError as exc:
        _fail(f"configuration error: {exc}")
        return EXIT_CONFIG_ERROR

    configure_logging(settings.log_level)

    database = checkpoint_path()
    if not _confirm_state_directory(database, stdin=sys.stdin):
        _fail(f"refusing to create Harness state at {database.parent}")
        return EXIT_CONFIG_ERROR

    if args.dashboard:
        from harness.workflow import TaskStore, create_dashboard_server

        store = TaskStore(database)
        server = create_dashboard_server(store, port=args.dashboard_port)
        try:
            print(f"Task dashboard: http://127.0.0.1:{server.server_port}")
            server.serve_forever()
        except KeyboardInterrupt:
            return EXIT_OK
        finally:
            server.server_close()
            store.close()

    dashboard = None
    try:
        from harness.workflow import TaskStore, create_dashboard_server

        store = TaskStore(database)
        try:
            server = create_dashboard_server(store, port=args.dashboard_port)
        except Exception:
            store.close()
            raise
        thread = threading.Thread(
            target=server.serve_forever, name="harness-dashboard", daemon=True
        )
        thread.start()
        dashboard = (server, thread, store)
        print(f"Task dashboard: http://127.0.0.1:{server.server_port}")
    except Exception as exc:
        logger.warning("could not start task dashboard: %s", _describe(exc))

    if orchestrator is None:
        try:
            orchestrator = _build_orchestrator(settings, definition, catalog)
        except Exception as exc:  # provider/credential problems surface here
            logger.debug("failed to initialize the chat model", exc_info=True)
            _fail(f"model initialization failed: {_describe(exc)}")
            if dashboard is not None:
                server, thread, store = dashboard
                server.shutdown()
                thread.join()
                server.server_close()
                store.close()
            return EXIT_CONFIG_ERROR

    try:
        if args.prompt is not None:
            return run_once(orchestrator, args.prompt)
        return run_repl(orchestrator)
    except KeyboardInterrupt:  # Ctrl-C is a normal way to leave the CLI
        logger.info("interrupted by user")
        sys.stderr.write("\n")
        sys.stderr.flush()
        return EXIT_INTERRUPTED
    finally:
        close = getattr(orchestrator, "close", None)
        if callable(close):
            close()
        if dashboard is not None:
            server, thread, store = dashboard
            server.shutdown()
            thread.join()
            server.server_close()
            store.close()


def _build_orchestrator(
    settings: Settings,
    definition: AgentDefinition | None = None,
    catalog: AgentCatalog | None = None,
    *,
    approval: ApprovalPolicy = deny_all,
    audit: AuditLog | None = None,
    base_dir: str | None = None,
) -> Orchestrator:
    """Build the model and the agent's tool list.

    ``approval`` defaults to :func:`harness.tools.policy.deny_all`; hosts that
    want destructive tools must inject an explicit approver.
    """

    model = create_chat_model(settings)
    tools = ()
    if definition is not None:
        tools = build_agent_tools(
            definition.tools,
            allowed_roots=definition.allowed_roots,
            approval=approval,
            audit=audit,
            base_dir=base_dir,
        )
    if definition is not None and catalog is not None:
        tools = (*tools, *build_subagent_tools(definition, catalog))
    return Orchestrator(
        model,
        system_prompt=settings.system_prompt,
        history_limit=settings.history_limit,
        recursion_limit=settings.recursion_limit,
        agent_name=definition.name if definition else "orchestrator",
        subagents=definition.subagents if definition else (),
        tools=tools,
    )


def run_once(orchestrator: Orchestrator, prompt: str) -> int:
    """Run a single turn and print the reply to stdout."""

    text = prompt.strip()
    if not text:
        _fail("prompt is empty")
        return EXIT_FAILURE

    try:
        reply = orchestrator.send(text)
    except Exception as exc:
        logger.debug("one-shot turn failed", exc_info=True)
        _fail(f"request failed: {_describe(exc)}")
        return EXIT_FAILURE

    print(reply)
    return EXIT_OK


def run_repl(
    orchestrator: Orchestrator,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Interactive loop; returns when the user exits or stdin reaches EOF."""

    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    interactive = bool(getattr(stdin, "isatty", lambda: False)())

    logger.info("interactive session started (thread_id=%s)", orchestrator.thread_id)
    if interactive:
        stdout.write("Type a message, /help for commands, exit or Ctrl-D to quit.\n")
        stdout.flush()

    while True:
        if interactive:
            stdout.write(PROMPT)
            stdout.flush()

        line = stdin.readline()
        if not line:  # EOF (Ctrl-D)
            if interactive:
                stdout.write("\n")
            stdout.flush()
            logger.info("interactive session ended by EOF")
            return EXIT_OK

        text = line.strip()
        if not text:
            continue

        command = text.lower()
        if command in EXIT_COMMANDS:
            logger.info("interactive session ended by command")
            return EXIT_OK
        if command in RESET_COMMANDS:
            orchestrator.reset()
            _write_line(stdout, "conversation reset", interactive, prefix="")
            continue
        if command in HELP_COMMANDS:
            for line_out in (
                "  <message>   send a message to the orchestrator",
                "  /reset      start a new conversation",
                "  /help       show this help",
                "  exit, quit  leave the session (Ctrl-D also works)",
            ):
                _write_line(stdout, line_out, interactive, prefix="")
            continue

        try:
            reply = orchestrator.send(text)
        except Exception as exc:
            logger.debug("turn failed", exc_info=True)
            stderr.write(f"error: {_describe(exc)}\n")
            stderr.flush()
            continue

        _write_line(stdout, reply or "(empty reply)", interactive)


def _write_line(
    stdout: TextIO, text: str, interactive: bool, *, prefix: str = REPLY_PREFIX
) -> None:
    if interactive and prefix:
        stdout.write(f"{prefix}{text}\n")
    else:
        stdout.write(f"{text}\n")
    stdout.flush()


def _describe(exc: BaseException) -> str:
    """Return a short, redacted description safe to show to a user."""

    message = redact(str(exc)).replace("\n", " ").strip()
    if not message:
        message = type(exc).__name__
    if len(message) > MAX_ERROR_LENGTH:
        message = f"{message[:MAX_ERROR_LENGTH]}..."
    return message


def _fail(message: str) -> None:
    sys.stderr.write(f"{message}\n")
    sys.stderr.flush()


def agent_config_dir() -> Path:
    """Return the configured agent directory, defaulting to the current workdir."""
    configured = os.environ.get("HARNESS_AGENT_CONFIG_DIR")
    return Path(configured) if configured else DEFAULT_AGENT_CONFIG_DIR


def _confirm_state_directory(database: Path, *, stdin: TextIO) -> bool:
    """Create the default project state directory only after interactive consent."""
    if database.parent.exists() or os.environ.get("HARNESS_CHECKPOINT_PATH"):
        return True
    if not bool(getattr(stdin, "isatty", lambda: False)()):
        return False
    try:
        answer = input(
            f"This workdir has no .harness environment. Create {database.parent}? [y/N] "
        )
    except (EOFError, OSError):
        return False
    if answer.strip().lower() not in {"y", "yes"}:
        return False
    database.parent.mkdir(parents=True, exist_ok=True)
    return True
