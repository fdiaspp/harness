"""Tests for sanitized logging."""

from __future__ import annotations

import logging
import sys

import pytest

from harness.logging_setup import (
    REDACTED,
    RedactingFormatter,
    RedactionFilter,
    collect_secrets,
    configure_logging,
    redact,
)

SECRET = "sk-test-1234567890abcdef"


def test_collect_secrets_uses_name_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("HARNESS_MODEL", "openai:gpt-4o-mini")
    monkeypatch.setenv("SHORT_KEY", "abc")

    secrets = collect_secrets()

    assert SECRET in secrets
    assert "openai:gpt-4o-mini" not in secrets
    assert "abc" not in secrets  # too short to be a real credential


def test_redact_masks_secret_values() -> None:
    text = f"request failed with Authorization: Bearer {SECRET}"

    assert redact(text, {SECRET}) == f"request failed with Authorization: Bearer {REDACTED}"


def test_redact_prefers_longest_match() -> None:
    assert redact("value=abcdef1234", {"abcdef", "abcdef1234"}) == f"value={REDACTED}"


def test_filter_redacts_message_and_args() -> None:
    record = logging.LogRecord(
        name="harness.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="auth failed for %s",
        args=(SECRET,),
        exc_info=None,
    )

    RedactionFilter({SECRET}).filter(record)

    assert record.getMessage() == f"auth failed for {REDACTED}"
    assert record.args == ()


def test_filter_redacts_traceback_text() -> None:
    record = logging.LogRecord(
        name="harness.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="boom",
        args=(),
        exc_info=None,
    )
    record.exc_text = f"Traceback ... {SECRET}"

    RedactionFilter({SECRET}).filter(record)

    assert record.exc_text == f"Traceback ... {REDACTED}"


def test_formatter_redacts_rendered_traceback() -> None:
    try:
        raise RuntimeError(f"provider rejected key {SECRET}")
    except RuntimeError:
        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="harness.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="turn failed",
        args=(),
        exc_info=exc_info,
    )

    output = RedactingFormatter("%(levelname)s %(message)s", secrets={SECRET}).format(record)

    assert SECRET not in output
    assert "provider rejected key ***" in output


def test_configure_logging_uses_redacting_handler() -> None:
    configure_logging("DEBUG")
    root = logging.getLogger()

    assert root.level == logging.DEBUG
    assert root.handlers
    handler = root.handlers[0]
    assert isinstance(handler.formatter, RedactingFormatter)
    assert any(isinstance(f, RedactionFilter) for f in handler.filters)
