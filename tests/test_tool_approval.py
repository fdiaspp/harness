"""Focused tests for tool approval semantics (default denial, explicit grants)."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.tools import (
    AuditLog,
    FileSystemPolicy,
    ToolContext,
    ToolDeniedError,
    ToolInvocation,
    approve_all,
    build_tools,
    deny_all,
    os_tools,
    require_approval,
)
from harness.tools.audit import DENIED, SUCCEEDED


def _context(root: Path, approval=deny_all) -> ToolContext:
    return ToolContext(
        policy=FileSystemPolicy([root], base_dir=root),
        audit=AuditLog(),
        approval=approval,
    )


def test_tool_context_defaults_to_deny_all() -> None:
    assert ToolContext().approval is deny_all
    assert deny_all(ToolInvocation(tool="os.delete", destructive=True)) is False


def test_default_policy_blocks_every_delete(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("data", encoding="utf-8")
    context = _context(tmp_path)
    tools = build_tools(["os.delete"], context)

    with pytest.raises(ToolDeniedError):
        tools[0].invoke({"path": "file.txt"})
    with pytest.raises(ToolDeniedError):
        os_tools.delete_path(context, "file.txt")
    assert target.exists()


def test_approver_receives_a_structured_invocation(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("data", encoding="utf-8")
    invocations: list[ToolInvocation] = []

    def approver(invocation: ToolInvocation) -> bool:
        invocations.append(invocation)
        return True

    context = _context(tmp_path, approval=approver)
    os_tools.delete_path(context, "file.txt")

    assert len(invocations) == 1
    invocation = invocations[0]
    assert invocation.tool == "os.delete"
    assert invocation.destructive is True
    assert invocation.arguments == {"path": "file.txt", "recursive": False}
    assert "delete" in invocation.reason


def test_denying_approver_keeps_the_file(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("data", encoding="utf-8")
    context = _context(tmp_path, approval=lambda invocation: False)

    with pytest.raises(ToolDeniedError, match="denied"):
        os_tools.delete_path(context, "file.txt")
    assert target.exists()
    assert context.audit.events[-1].outcome == DENIED


def test_raising_approver_fails_closed(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("data", encoding="utf-8")

    def approver(invocation: ToolInvocation) -> bool:
        raise RuntimeError("approval service offline")

    context = _context(tmp_path, approval=approver)

    with pytest.raises(ToolDeniedError, match="approval policy failed"):
        os_tools.delete_path(context, "file.txt")
    assert target.exists()


def test_read_does_not_consult_the_approver(tmp_path: Path) -> None:
    (tmp_path / "file.txt").write_text("data", encoding="utf-8")
    calls: list[ToolInvocation] = []

    def approver(invocation: ToolInvocation) -> bool:
        calls.append(invocation)
        return False

    context = _context(tmp_path, approval=approver)

    assert os_tools.read_text(context, "file.txt") == "data"
    assert calls == []
    assert context.audit.events[-1].outcome == SUCCEEDED


def test_explicit_approval_allows_actions_denied_by_default() -> None:
    invocation = ToolInvocation(tool="os.delete", destructive=True)

    with pytest.raises(ToolDeniedError):
        require_approval(deny_all, invocation)
    require_approval(approve_all, invocation)
