"""Sanitized logging setup.

Log records may contain provider error messages, request payloads or headers
that embed credentials. Two safeguards are applied before anything reaches the
terminal:

* a :class:`RedactionFilter` replaces the values of secret-looking environment
  variables with ``***`` in both the formatted message and the traceback text;
* the CLI only ever prints short, sanitized summaries instead of raw exception
  reprs.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping

REDACTED = "***"
LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"

# Environment variable name fragments that indicate a credential.
SECRET_NAME_HINTS: tuple[str, ...] = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
)

# Ignore very short values: replacing them would corrupt unrelated text.
_MIN_SECRET_LENGTH = 8

_configured = False


def collect_secrets(environ: Mapping[str, str] | None = None) -> set[str]:
    """Return values of environment variables that look like credentials."""

    env = os.environ if environ is None else environ
    secrets: set[str] = set()
    for name, value in env.items():
        if len(value) < _MIN_SECRET_LENGTH:
            continue
        if any(hint in name.upper() for hint in SECRET_NAME_HINTS):
            secrets.add(value)
    return secrets


def redact(text: str, secrets: Iterable[str] | None = None) -> str:
    """Replace every known secret value in ``text`` with ``***``."""

    candidates = collect_secrets() if secrets is None else secrets
    # Longest first so a secret that contains another one is masked completely.
    for secret in sorted(candidates, key=len, reverse=True):
        if secret:
            text = text.replace(secret, REDACTED)
    return text


class RedactionFilter(logging.Filter):
    """Logging filter that masks credentials in messages and tracebacks."""

    def __init__(self, secrets: Iterable[str] | None = None) -> None:
        super().__init__()
        self._secrets = collect_secrets() if secrets is None else set(secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage(), self._secrets)
        record.args = ()
        if record.exc_text:
            record.exc_text = redact(record.exc_text, self._secrets)
        return True


class RedactingFormatter(logging.Formatter):
    """Formatter that redacts the fully rendered record.

    Tracebacks are rendered by the formatter, after filters run, so masking the
    final string is the only way to guarantee exception text is sanitized too.
    """

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        *,
        secrets: Iterable[str] | None = None,
    ) -> None:
        super().__init__(fmt, datefmt)
        self._secrets = collect_secrets() if secrets is None else set(secrets)

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record), self._secrets)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once, writing sanitized records to stderr."""

    global _configured

    root = logging.getLogger()
    root.setLevel(level.upper())
    if _configured:
        return

    secrets = collect_secrets()
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingFormatter(LOG_FORMAT, secrets=secrets))
    handler.addFilter(RedactionFilter(secrets))
    root.handlers.clear()
    root.addHandler(handler)
    _configured = True
