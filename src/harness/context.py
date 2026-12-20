"""Fresh client context injected into every model invocation.

The context describes the machine the harness runs on: the current working
directory, the current UTC time and the operating system user. It is rebuilt for
every call to the model, so a long tool loop or a subagent delegation never
reuses stale information, and it is passed as its own ``SystemMessage`` so the
agent's authored system prompt stays untouched.

The generated text is intentionally *not* stored in the graph state: the
orchestrator builds it inside its node on each invocation, which keeps the
conversation history free of machine-specific, time-sensitive noise.

Tests inject ``now``, ``workdir`` and ``environ`` to stay deterministic; the
defaults read the real process environment and clock.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import UTC, datetime

CONTEXT_HEADER = "Client context (generated for this request):"
WORKDIR_LABEL = "Current working directory"
UTC_TIME_LABEL = "Current UTC time"
USERNAME_LABEL = "Username"

# Environment variables checked in order; the first non-empty value wins.
USERNAME_ENV_VARS = ("USER", "USERNAME")

UTC_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def resolve_username(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the OS username, preferring ``USER`` over ``USERNAME``.

    Missing, blank or whitespace-only values are treated as unavailable, and the
    result is flattened to a single line so it cannot break the context block.
    """

    env = os.environ if environ is None else environ
    for variable in USERNAME_ENV_VARS:
        value = " ".join((env.get(variable) or "").split())
        if value:
            return value
    return None


def _format_utc(now: datetime | None) -> str:
    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).strftime(UTC_TIMESTAMP_FORMAT)


def build_client_context(
    *,
    workdir: str | os.PathLike[str] | None = None,
    now: datetime | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Build the client context block for one model invocation.

    The block always carries the working directory and the current UTC
    timestamp; the username line is omitted when neither ``USER`` nor
    ``USERNAME`` is set.
    """

    directory = os.fspath(workdir) if workdir is not None else os.getcwd()
    lines = [
        CONTEXT_HEADER,
        f"- {WORKDIR_LABEL}: {directory}",
        f"- {UTC_TIME_LABEL}: {_format_utc(now)}",
    ]

    username = resolve_username(environ)
    if username is not None:
        lines.append(f"- {USERNAME_LABEL}: {username}")
    return "\n".join(lines)
