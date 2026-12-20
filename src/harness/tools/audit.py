"""Structured audit trail for tool calls.

Every tool outcome (``succeeded``, ``failed``, ``denied``) is recorded as an
:class:`AuditEvent` and emitted through the ``harness.tools.audit`` logger. Paths
and details pass through the same credential redaction as the rest of the
harness, so a tool error that echoes configuration cannot leak a secret.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from harness.logging_setup import redact

audit_logger = logging.getLogger("harness.tools.audit")

SUCCEEDED = "succeeded"
FAILED = "failed"
DENIED = "denied"

_MAX_DETAIL_LENGTH = 200


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """One tool call outcome, safe to log or export."""

    tool: str
    action: str
    outcome: str
    path: str = ""
    detail: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def as_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "tool": self.tool,
            "action": self.action,
            "outcome": self.outcome,
            "path": self.path,
            "detail": self.detail,
        }


class AuditLog:
    """In-memory event buffer with a redacted logging sink.

    The buffer exists so a host can inspect recent tool activity (and tests can
    assert on it) without scraping logs; the logger is the observability path.
    """

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = audit_logger if logger is None else logger
        self.events: list[AuditEvent] = []

    def record(
        self,
        *,
        tool: str,
        action: str,
        outcome: str,
        path: str = "",
        detail: str = "",
    ) -> AuditEvent:
        event = AuditEvent(
            tool=tool,
            action=action,
            outcome=outcome,
            path=_sanitize(path),
            detail=_sanitize(detail),
        )
        self.events.append(event)
        self._logger.info(
            "tool=%s action=%s outcome=%s path=%s%s",
            event.tool,
            event.action,
            event.outcome,
            event.path,
            f" detail={event.detail}" if event.detail else "",
        )
        return event


def _sanitize(text: str) -> str:
    return redact(str(text))[:_MAX_DETAIL_LENGTH]
