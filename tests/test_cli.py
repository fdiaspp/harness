"""Tests for the CLI, using the fake model and in-memory streams."""

from __future__ import annotations

import io
import urllib.error
import urllib.request

import pytest
from langchain_core.messages import HumanMessage

from fake_model import FakeChatModel
from harness import cli
from harness.agent import Orchestrator
from harness.config import Settings
from harness.storage import checkpoint_path


def test_checkpoint_path_uses_current_workdir_and_override(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HARNESS_CHECKPOINT_PATH", raising=False)
    assert checkpoint_path() == tmp_path / ".harness" / "checkpoints.sqlite"
    monkeypatch.setenv("HARNESS_CHECKPOINT_PATH", str(tmp_path / "custom.sqlite"))
    assert checkpoint_path() == tmp_path / "custom.sqlite"


def test_agent_config_dir_defaults_to_current_workdir(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HARNESS_AGENT_CONFIG_DIR", raising=False)

    assert cli.agent_config_dir() == cli.DEFAULT_AGENT_CONFIG_DIR


def test_agent_config_dir_uses_environment_override(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HARNESS_AGENT_CONFIG_DIR", str(tmp_path))

    assert cli.agent_config_dir() == tmp_path


def test_default_launches_bun_from_tui_directory(monkeypatch, tmp_path) -> None:
    tui_dir = tmp_path / "tui"
    (tui_dir / "node_modules" / "@opentui" / "core").mkdir(parents=True)
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "src" / "harness" / "cli.py"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/bun" if name == "bun" else None)
    calls = []

    class Process:
        def wait(self):
            return 7

    def popen(command, *, cwd):
        calls.append((command, cwd))
        return Process()

    monkeypatch.setattr(cli.subprocess, "Popen", popen)
    assert cli.main([]) == 7
    assert calls == [(["/usr/bin/bun", "src/index.ts"], tui_dir)]


def test_default_invokes_absolute_home_bun_fallback_directly(
    monkeypatch, tmp_path
) -> None:
    tui_dir = tmp_path / "tui"
    (tui_dir / "node_modules" / "@opentui" / "core").mkdir(parents=True)
    home_bun = tmp_path / ".bun" / "bin" / "bun"
    home_bun.parent.mkdir(parents=True)
    home_bun.write_text("#!/bin/sh\n")
    home_bun.chmod(0o755)
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "src" / "harness" / "cli.py"))
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda _name: None)
    calls = []

    class Process:
        def wait(self):
            return 0

    def popen(command, *, cwd):
        calls.append((command, cwd))
        return Process()

    monkeypatch.setattr(cli.subprocess, "Popen", popen)
    assert cli.main([]) == cli.EXIT_OK
    assert calls == [([str(home_bun), "src/index.ts"], tui_dir)]


def test_default_reports_missing_bun(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda _name: None)
    assert cli.main([]) == cli.EXIT_CONFIG_ERROR
    assert "requires an interactive terminal" in capsys.readouterr().err


@pytest.mark.parametrize("fallback_state", ["missing", "non_executable"])
def test_find_bun_ignores_broken_home_fallback(
    tmp_path, monkeypatch: pytest.MonkeyPatch, fallback_state: str
) -> None:
    home_bun = tmp_path / ".bun" / "bin" / "bun"
    home_bun.parent.mkdir(parents=True)
    if fallback_state == "non_executable":
        home_bun.write_text("#!/bin/sh\n")
        home_bun.chmod(0o644)
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda _name: None)

    assert cli._find_bun() is None


def test_find_bun_uses_executable_home_fallback(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    home_bun = tmp_path / ".bun" / "bin" / "bun"
    home_bun.parent.mkdir(parents=True)
    home_bun.write_text("#!/bin/sh\n")
    home_bun.chmod(0o755)
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda _name: None)

    assert cli._find_bun() == str(home_bun)


def test_bun_bootstrap_runs_official_script_after_consent(monkeypatch) -> None:
    class TTY(io.StringIO):
        def isatty(self):
            return True

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def geturl(self):
            return "https://bun.sh/install"

        def read(self, _size):
            return b"printf installer-ran\\n"

    calls = []
    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")

    def run(command, **kwargs):
        from pathlib import Path

        calls.append((command, kwargs, Path(command[1]).read_text()))

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr(cli.subprocess, "run", run)
    assert cli._bootstrap_bun(stdin=TTY(""))
    assert calls[0][0][0] == "bash"
    assert calls[0][1]["stdin"] == cli.subprocess.DEVNULL
    assert calls[0][2] == "printf installer-ran\\n"


def test_bun_bootstrap_cancel_does_not_execute(monkeypatch) -> None:
    class TTY(io.StringIO):
        def isatty(self):
            return True

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def geturl(self):
            return "https://bun.sh/install"

        def read(self, _size):
            return b"unsafe"

    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    monkeypatch.setattr(
        cli.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("must not execute")
    )
    assert not cli._bootstrap_bun(stdin=TTY(""))


def test_bun_bootstrap_reports_installer_failure(monkeypatch, capsys) -> None:
    class TTY(io.StringIO):
        def isatty(self):
            return True

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def geturl(self):
            return "https://bun.sh/install"

        def read(self, _size):
            return b"installer"

    class Result:
        returncode = 9

    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    monkeypatch.setattr(cli.subprocess, "run", lambda *_args, **_kwargs: Result())
    assert not cli._bootstrap_bun(stdin=TTY(""))
    assert "exit code 9" in capsys.readouterr().err


def test_default_refuses_noninteractive_dependency_install(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "src" / "harness" / "cli.py"))
    monkeypatch.setattr(cli.shutil, "which", lambda _name: "/usr/bin/bun")
    assert cli.main([]) == cli.EXIT_CONFIG_ERROR
    assert "declined" in capsys.readouterr().err


def test_tui_install_requires_explicit_consent(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "src" / "harness" / "cli.py"))
    monkeypatch.setattr(cli.shutil, "which", lambda _name: "/usr/bin/bun")

    assert cli.main([]) == cli.EXIT_CONFIG_ERROR
    assert "declined" in capsys.readouterr().err


def test_tui_interrupt_terminates_subprocess(monkeypatch, tmp_path) -> None:
    tui_dir = tmp_path / "tui"
    (tui_dir / "node_modules" / "@opentui" / "core").mkdir(parents=True)
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "src" / "harness" / "cli.py"))
    monkeypatch.setattr(cli.shutil, "which", lambda _name: "/usr/bin/bun")

    class Process:
        terminated = False

        def wait(self, timeout=None):
            if timeout is None:
                raise KeyboardInterrupt
            return 0

        def terminate(self):
            self.terminated = True

    process = Process()
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_args, **_kwargs: process)
    assert cli.main([]) == cli.EXIT_INTERRUPTED
    assert process.terminated


@pytest.mark.parametrize(("answer", "expected"), [("yes", True), ("no", False)])
def test_state_directory_confirmation(tmp_path, answer, expected, monkeypatch) -> None:
    class TTY(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr("builtins.input", lambda _prompt: answer)
    database = tmp_path / ".harness" / "checkpoints.sqlite"
    assert cli._confirm_state_directory(database, stdin=TTY("")) is expected
    assert database.parent.exists() is expected


def test_noninteractive_state_confirmation_refuses_without_creating(tmp_path) -> None:
    database = tmp_path / ".harness" / "checkpoints.sqlite"
    assert not cli._confirm_state_directory(database, stdin=io.StringIO(""))
    assert not database.parent.exists()


def _orchestrator(model: FakeChatModel) -> Orchestrator:
    settings = Settings()
    return Orchestrator(
        model,
        system_prompt=settings.system_prompt,
        history_limit=settings.history_limit,
        recursion_limit=settings.recursion_limit,
    )


def _run_repl(orchestrator: Orchestrator, stdin_text: str) -> tuple[int, str, str]:
    stdin = io.StringIO(stdin_text)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = cli.run_repl(orchestrator, stdin=stdin, stdout=stdout, stderr=stderr)

    return code, stdout.getvalue(), stderr.getvalue()


def test_repl_answers_then_exits_on_exit_command(fake_model: FakeChatModel) -> None:
    fake_model.responses = ["hi there"]

    code, stdout, stderr = _run_repl(_orchestrator(fake_model), "hello\nexit\n")

    assert code == cli.EXIT_OK
    assert stdout == "hi there\n"
    assert stderr == ""


@pytest.mark.parametrize("command", ["quit", "EXIT", "  Quit  ", "/quit", ":q"])
def test_repl_exits_on_quit_variants(fake_model: FakeChatModel, command: str) -> None:
    code, stdout, _ = _run_repl(_orchestrator(fake_model), f"{command}\n")

    assert code == cli.EXIT_OK
    assert stdout == ""


def test_repl_exits_on_eof(fake_model: FakeChatModel) -> None:
    fake_model.responses = ["last words"]

    code, stdout, _ = _run_repl(_orchestrator(fake_model), "hello\n")

    assert code == cli.EXIT_OK
    assert stdout == "last words\n"


def test_repl_ignores_blank_lines(fake_model: FakeChatModel) -> None:
    fake_model.responses = ["ok"]

    code, stdout, _ = _run_repl(_orchestrator(fake_model), "\n   \n\nhi\nquit\n")

    assert code == cli.EXIT_OK
    assert stdout == "ok\n"
    assert len(fake_model.calls) == 1


def test_repl_help_lists_commands(fake_model: FakeChatModel) -> None:
    code, stdout, _ = _run_repl(_orchestrator(fake_model), "/help\nquit\n")

    assert code == cli.EXIT_OK
    assert "/reset" in stdout
    assert fake_model.calls == []


def test_repl_reset_starts_new_conversation(fake_model: FakeChatModel) -> None:
    fake_model.responses = ["one", "two"]
    orchestrator = _orchestrator(fake_model)

    _run_repl(orchestrator, "first\n/reset\nsecond\nquit\n")

    humans = [m.content for m in fake_model.last_prompt() if isinstance(m, HumanMessage)]
    assert humans == ["second"]


def test_repl_reports_errors_and_continues(fake_model: FakeChatModel) -> None:
    fake_model.fail_with = "provider unavailable"
    orchestrator = _orchestrator(fake_model)

    code, stdout, stderr = _run_repl(orchestrator, "hello\nquit\n")

    assert code == cli.EXIT_OK
    assert stdout == ""
    assert stderr.startswith("error: ")
    assert "provider unavailable" in stderr


def test_repl_redacts_secrets_from_error_output(
    fake_model: FakeChatModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-live-abcdef1234567890"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    fake_model.fail_with = f"401 invalid api key {secret}"

    _, _, stderr = _run_repl(_orchestrator(fake_model), "hello\nquit\n")

    assert secret not in stderr
    assert "***" in stderr


def test_run_once_prints_reply(fake_model: FakeChatModel) -> None:
    fake_model.responses = ["single shot"]

    assert cli.run_once(_orchestrator(fake_model), "  hi  ") == cli.EXIT_OK


def test_run_once_rejects_empty_prompt(fake_model: FakeChatModel) -> None:
    assert cli.run_once(_orchestrator(fake_model), "   ") == cli.EXIT_FAILURE


def test_main_prompt_mode_uses_injected_orchestrator(
    fake_model: FakeChatModel, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_model.responses = ["piped answer"]

    code = cli.main(["--prompt", "hello"], orchestrator=_orchestrator(fake_model))

    assert code == cli.EXIT_OK
    output = capsys.readouterr().out
    assert "Task dashboard: http://127.0.0.1:" in output
    assert output.endswith("piped answer\n")


def test_main_starts_and_stops_dashboard_for_one_shot(
    fake_model: FakeChatModel, monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    from harness import workflow

    created = []
    original = workflow.create_dashboard_server

    def create(store, *, port):
        server = original(store, port=port)
        created.append(server)
        return server

    monkeypatch.setattr(workflow, "create_dashboard_server", create)
    monkeypatch.setenv("HARNESS_CHECKPOINT_PATH", str(tmp_path / "tasks.sqlite"))
    fake_model.responses = ["done"]

    code = cli.main(
        ["--prompt", "hello", "--dashboard-port", "0"],
        orchestrator=_orchestrator(fake_model),
    )

    output = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert len(created) == 1
    url = next(
        line.split(": ", 1)[1] for line in output.splitlines() if line.startswith("Task dashboard:")
    )
    assert url == f"http://127.0.0.1:{created[0].server_port}"
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(url + "/api/plans", timeout=1)


def test_api_startup_publishes_ephemeral_dashboard_url_and_closes_services(
    fake_model: FakeChatModel, monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    from harness import local_api

    monkeypatch.setenv("HARNESS_CHECKPOINT_PATH", str(tmp_path / "tasks.sqlite"))
    monkeypatch.setattr(cli, "_confirm_state_directory", lambda *_args, **_kwargs: True)
    created = []
    class StoppingServer:
        server_port = 43210

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            created.append("api-closed")

    def create_api(*args, **kwargs):
        created.append("api-started")
        return StoppingServer()

    monkeypatch.setattr(local_api, "create_api_server", create_api)
    code = cli.main(
        ["--api", "--api-port", "0", "--dashboard-port", "0"],
        orchestrator=_orchestrator(fake_model),
    )
    output = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "HARNESS_API_URL=http://127.0.0.1:43210" in output
    dashboard_url = next(
        line.split("=", 1)[1]
        for line in output.splitlines()
        if line.startswith("HARNESS_DASHBOARD_URL=")
    )
    assert dashboard_url.startswith("http://127.0.0.1:")
    assert int(dashboard_url.rsplit(":", 1)[1]) > 0
    assert created == ["api-started", "api-closed"]


def test_main_interactive_mode_reads_stdin(
    fake_model: FakeChatModel,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_model.responses = ["hi"]
    monkeypatch.setattr("sys.stdin", io.StringIO("hello\nquit\n"))

    code = cli.main(["--cli"], orchestrator=_orchestrator(fake_model))

    assert code == cli.EXIT_OK
    output = capsys.readouterr().out
    assert "Task dashboard: http://127.0.0.1:" in output
    assert output.endswith("hi\n")


def test_main_reports_configuration_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HARNESS_TEMPERATURE", "hot")

    code = cli.main(["--cli"])

    assert code == cli.EXIT_CONFIG_ERROR
    assert "configuration error" in capsys.readouterr().err


def test_main_reports_model_initialization_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A missing provider SDK surfaces during model construction, so the CLI must
    # fail fast with a sanitized message instead of hanging or dumping a traceback.
    def raise_import_error(settings: Settings) -> None:
        raise ImportError("No module named 'langchain_ollama'")

    monkeypatch.setattr(cli, "create_chat_model", raise_import_error)

    code = cli.main(["--prompt", "hello"])

    assert code == cli.EXIT_CONFIG_ERROR
    captured = capsys.readouterr()
    assert captured.out.startswith("Task dashboard: http://127.0.0.1:")
    assert "model initialization failed" in captured.err


def test_main_reports_unknown_provider(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HARNESS_PROVIDER", "nope")

    code = cli.main(["--prompt", "hello"])

    assert code == cli.EXIT_CONFIG_ERROR
    captured = capsys.readouterr()
    assert captured.out.startswith("Task dashboard: http://127.0.0.1:")
    assert "model initialization failed" in captured.err
    assert "unknown LLM provider" in captured.err


def test_parser_exposes_version() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])

    assert excinfo.value.code == 0


def test_main_handles_keyboard_interrupt(
    fake_model: FakeChatModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    class InterruptingStdin(io.StringIO):
        def readline(self, *args: object, **kwargs: object) -> str:
            raise KeyboardInterrupt

    monkeypatch.setattr("sys.stdin", InterruptingStdin(""))

    code = cli.main(["--cli"], orchestrator=_orchestrator(fake_model))

    assert code == cli.EXIT_INTERRUPTED
