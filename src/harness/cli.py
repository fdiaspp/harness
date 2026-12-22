"""Command line interface for the harness.

Two entry modes are supported:

* interactive (``--cli``) - a small REPL that ends on ``exit``, ``quit`` or EOF;
* one shot (``--prompt``) - a single turn printed to stdout, useful in scripts.

Errors are reported as short sanitized lines on stderr; tracebacks are only
emitted through the logger at ``DEBUG`` level.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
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
    parser.add_argument("--api", action="store_true", help="serve the local conversation API")
    parser.add_argument("--cli", action="store_true", help="use the Python REPL instead of the TUI")
    parser.add_argument(
        "--api-port", type=int, default=0, help="API port (0 selects an available port)"
    )
    return parser


def main(argv: Sequence[str] | None = None, *, orchestrator: Orchestrator | None = None) -> int:
    """CLI entry point.

    ``orchestrator`` is a test seam: production callers leave it as ``None`` so
    the model is built from the environment, while tests inject a fake-backed
    orchestrator and never touch a provider.
    """

    args = build_parser().parse_args(argv)

    if not args.cli and not args.api and not args.dashboard and args.prompt is None:
        return launch_tui()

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

    if args.api:
        from harness.local_api import create_api_server
        from harness.workflow import TaskStore, create_dashboard_server

        if orchestrator is None:
            orchestrator = _build_orchestrator(settings, definition, catalog)
        database = checkpoint_path()
        if not _confirm_state_directory(database, stdin=sys.stdin):
            _fail(f"refusing to create Harness state at {database.parent}")
            close = getattr(orchestrator, "close", None)
            if callable(close):
                close()
            return EXIT_CONFIG_ERROR
        store = TaskStore(database)
        dashboard = None
        server = None
        dashboard_thread = None
        try:
            dashboard = create_dashboard_server(store, port=args.dashboard_port)
            server = create_api_server(orchestrator, port=args.api_port)
            print(f"HARNESS_API_URL=http://127.0.0.1:{server.server_port}", flush=True)
            print(
                f"HARNESS_DASHBOARD_URL=http://127.0.0.1:{dashboard.server_port}",
                flush=True,
            )
            dashboard_thread = threading.Thread(
                target=dashboard.serve_forever,
                name="harness-dashboard",
                daemon=True,
            )
            dashboard_thread.start()
            server.serve_forever()
        except KeyboardInterrupt:
            return EXIT_OK
        finally:
            if server is not None:
                server.server_close()
            if dashboard is not None:
                dashboard.shutdown()
                if dashboard_thread is not None:
                    dashboard_thread.join()
                dashboard.server_close()
            store.close()
            close = getattr(orchestrator, "close", None)
            if callable(close):
                close()
        return EXIT_OK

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


def launch_tui() -> int:
    """Run OpenTUI, requesting consent for every downloaded installer."""
    project_root = Path(__file__).resolve().parents[2]
    tui_dir = project_root / "tui"
    bun = _find_bun()
    if bun is None:
        if not _bootstrap_bun(stdin=sys.stdin):
            return EXIT_CONFIG_ERROR
        bun = _find_bun()
        if bun is None:
            _fail("Bun installer completed but Bun was not found in ~/.bun/bin")
            return EXIT_CONFIG_ERROR
    if not (tui_dir / "node_modules" / "@opentui" / "core").exists():
        if not _confirm_tui_install(tui_dir, stdin=sys.stdin):
            _fail("TUI dependency installation declined or requires an interactive terminal")
            return EXIT_CONFIG_ERROR
        try:
            result = subprocess.run(
                [str(bun), "install", "--frozen-lockfile"],
                cwd=tui_dir,
                check=False,
            )
        except OSError as exc:
            _fail(f"could not install TUI dependencies: {_describe(exc)}")
            return EXIT_FAILURE
        if result.returncode != 0:
            _fail(f"TUI dependency installation failed with exit code {result.returncode}")
            return result.returncode
        if not (tui_dir / "node_modules" / "@opentui" / "core").exists():
            _fail("TUI dependencies remain unavailable after installation")
            return EXIT_CONFIG_ERROR

    try:
        # Invoke the resolved executable directly: Bun installed under
        # ~/.bun/bin may not be on PATH, so `bun run` can fail when it tries
        # to resolve the script's `bun` command by name.
        process = subprocess.Popen([str(bun), "src/index.ts"], cwd=tui_dir)
    except OSError as exc:
        _fail(f"could not start TUI: {_describe(exc)}")
        return EXIT_FAILURE
    try:
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return EXIT_INTERRUPTED


def _confirm_tui_install(tui_dir: Path, *, stdin: TextIO) -> bool:
    """Ask before Bun downloads project dependencies."""
    if not bool(getattr(stdin, "isatty", lambda: False)()):
        return False
    try:
        prompt = (
            "TUI dependencies are missing. Run 'bun install --frozen-lockfile' "
            f"in {tui_dir}? [y/N] "
        )
        answer = input(prompt)
    except (EOFError, OSError):
        return False
    return answer.strip().lower() in {"y", "yes"}


def _find_bun() -> str | None:
    """Resolve executable Bun from PATH, then from the standard home install path."""
    path_bun = shutil.which("bun")
    if path_bun is not None:
        return path_bun

    home_bun = Path.home() / ".bun" / "bin" / "bun"
    if home_bun.is_file() and os.access(home_bun, os.X_OK):
        return str(home_bun)
    return None


def _bootstrap_bun(*, stdin: TextIO) -> bool:
    """Download and explicitly approve Bun's official installer before execution."""
    if sys.platform not in {"linux", "darwin"}:
        _fail("Automatic Bun installation supports Linux and macOS only; install Bun manually.")
        return False
    if not bool(getattr(stdin, "isatty", lambda: False)()):
        _fail("Bun is missing; automatic installation requires an interactive terminal.")
        return False
    url = "https://bun.sh/install"
    try:
        request = urllib.request.Request(url, headers={"User-Agent": f"harness/{__version__}"})
        with urllib.request.urlopen(request, timeout=15) as response:
            final_url = response.geturl()
            if not final_url.startswith("https://bun.sh/"):
                _fail("Bun installer download redirected outside bun.sh; refusing.")
                return False
            script = response.read(1_000_001)
    except (OSError, urllib.error.URLError) as exc:
        _fail(f"could not download Bun installer: {_describe(exc)}")
        return False
    if len(script) > 1_000_000:
        _fail("Bun installer is unexpectedly large; refusing to execute it.")
        return False
    try:
        text = script.decode("utf-8")
    except UnicodeDecodeError:
        _fail("Bun installer is not valid UTF-8; refusing to execute it.")
        return False
    digest = hashlib.sha256(script).hexdigest()
    print(
        f"Downloaded Bun's official installer from {url} ({len(script)} bytes, "
        f"SHA-256 {digest}). It will run as the current user; no sudo is used.",
        file=sys.stderr,
        flush=True,
    )
    print(
        f"\n--- downloaded installer source ({url}) ---\n{text}\n--- end installer source ---",
        file=sys.stderr,
        flush=True,
    )
    if not _confirm_bun_install(stdin=stdin):
        _fail("Bun installation declined.")
        return False
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".sh") as handle:
            handle.write(text)
            handle.flush()
            result = subprocess.run(
                ["bash", handle.name],
                check=False,
                stdin=subprocess.DEVNULL,
            )
    except OSError as exc:
        _fail(f"could not execute Bun installer: {_describe(exc)}")
        return False
    if result.returncode != 0:
        _fail(f"Bun installer failed with exit code {result.returncode}.")
        return False
    return True


def _confirm_bun_install(*, stdin: TextIO) -> bool:
    try:
        answer = input("Execute this downloaded installer as your user? [y/N] ")
    except (EOFError, OSError):
        return False
    return answer.strip().lower() in {"y", "yes"}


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
            reply = orchestrator.send(
                text,
                clarify=lambda question: input(f"planner> {question}\nyou> "),
            )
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
