"""Tests for os.read, os.write and os.delete, including audit behaviour."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.tools import (
    AuditLog,
    FileSystemPolicy,
    ToolContext,
    ToolDeniedError,
    ToolError,
    approve_all,
    deny_all,
    os_tools,
)
from harness.tools.audit import DENIED, FAILED, SUCCEEDED


def _context(root: Path, approval=approve_all) -> ToolContext:
    return ToolContext(
        policy=FileSystemPolicy([root], base_dir=root),
        audit=AuditLog(),
        approval=approval,
    )


def test_read_returns_utf8_text(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("olá\n", encoding="utf-8")
    context = _context(tmp_path)

    assert os_tools.read_text(context, "notes.txt") == "olá\n"
    assert context.audit.events[-1].outcome == SUCCEEDED
    assert context.audit.events[-1].tool == "os.read"


def test_read_rejects_missing_file(tmp_path: Path) -> None:
    context = _context(tmp_path)

    with pytest.raises(ToolError, match="does not exist"):
        os_tools.read_text(context, "missing.txt")
    assert context.audit.events[-1].outcome == FAILED


def test_read_rejects_directory(tmp_path: Path) -> None:
    (tmp_path / "folder").mkdir()

    with pytest.raises(ToolError, match="directory"):
        os_tools.read_text(_context(tmp_path), "folder")


def test_read_rejects_binary_content(tmp_path: Path) -> None:
    (tmp_path / "bin.dat").write_bytes(b"\xff\xfe\x00")

    with pytest.raises(ToolError, match="UTF-8"):
        os_tools.read_text(_context(tmp_path), "bin.dat")


def test_read_enforces_max_bytes(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("0123456789", encoding="utf-8")

    with pytest.raises(ToolError, match="larger than 5 bytes"):
        os_tools.read_text(_context(tmp_path), "big.txt", max_bytes=5)


@pytest.mark.parametrize("max_bytes", [0, -1, True, 6_000_000])
def test_read_rejects_invalid_max_bytes(tmp_path: Path, max_bytes: object) -> None:
    with pytest.raises(ToolError, match="max_bytes"):
        os_tools.read_text(_context(tmp_path), "file.txt", max_bytes=max_bytes)  # type: ignore[arg-type]


def test_read_rejects_paths_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(ToolError, match="outside the allowed filesystem roots"):
        os_tools.read_text(_context(root), str(outside))


def test_read_rejects_parent_traversal(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()

    with pytest.raises(ToolError, match="parent traversal"):
        os_tools.read_text(_context(root), "../secret.txt")


def test_write_creates_file_and_reports_size(tmp_path: Path) -> None:
    context = _context(tmp_path)

    message = os_tools.write_text(context, "new.txt", "hello")

    assert "wrote 5 bytes" in message
    assert (tmp_path / "new.txt").read_text(encoding="utf-8") == "hello"
    assert context.audit.events[-1].outcome == SUCCEEDED


def test_write_overwrites_existing_file(tmp_path: Path) -> None:
    (tmp_path / "file.txt").write_text("old", encoding="utf-8")

    os_tools.write_text(_context(tmp_path), "file.txt", "new")

    assert (tmp_path / "file.txt").read_text(encoding="utf-8") == "new"


def test_write_requires_existing_parent_by_default(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="parent directory does not exist"):
        os_tools.write_text(_context(tmp_path), "nested/file.txt", "data")


def test_write_can_create_parents(tmp_path: Path) -> None:
    os_tools.write_text(_context(tmp_path), "nested/file.txt", "data", create_parents=True)

    assert (tmp_path / "nested" / "file.txt").read_text(encoding="utf-8") == "data"


def test_write_refuses_directories(tmp_path: Path) -> None:
    (tmp_path / "folder").mkdir()

    with pytest.raises(ToolError, match="is a directory"):
        os_tools.write_text(_context(tmp_path), "folder", "data")


def test_write_rejects_non_string_content(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="content must be a string"):
        os_tools.write_text(_context(tmp_path), "file.txt", 123)  # type: ignore[arg-type]


def test_write_rejects_paths_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    outside = tmp_path / "escape.txt"

    with pytest.raises(ToolError, match="outside the allowed filesystem roots"):
        os_tools.write_text(_context(root), str(outside), "data")
    assert not outside.exists()
    with pytest.raises(ToolError, match="parent traversal"):
        os_tools.write_text(_context(root), "../escape.txt", "data")


def test_delete_requires_approval(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("data", encoding="utf-8")
    context = _context(tmp_path, approval=deny_all)

    with pytest.raises(ToolDeniedError, match="denied"):
        os_tools.delete_path(context, "file.txt")
    assert target.exists()
    assert context.audit.events[-1].outcome == DENIED


def test_delete_removes_approved_file(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("data", encoding="utf-8")
    context = _context(tmp_path)

    message = os_tools.delete_path(context, "file.txt")

    assert "removed file" in message
    assert not target.exists()
    assert context.audit.events[-1].outcome == SUCCEEDED


def test_delete_refuses_directory_without_recursive(tmp_path: Path) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()

    with pytest.raises(ToolError, match="recursive=true"):
        os_tools.delete_path(_context(tmp_path), "folder")
    assert folder.exists()


def test_delete_removes_directory_tree_with_recursive_and_approval(tmp_path: Path) -> None:
    folder = tmp_path / "folder"
    (folder / "nested").mkdir(parents=True)
    (folder / "nested" / "file.txt").write_text("data", encoding="utf-8")
    seen: list[object] = []

    def approver(invocation: object) -> bool:
        seen.append(invocation)
        return True

    message = os_tools.delete_path(_context(tmp_path, approval=approver), "folder", recursive=True)

    assert "removed directory tree" in message
    assert not folder.exists()
    assert len(seen) == 1


def test_delete_refuses_missing_path(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="does not exist"):
        os_tools.delete_path(_context(tmp_path), "missing.txt")


def test_delete_refuses_the_allowed_root(tmp_path: Path) -> None:
    context = _context(tmp_path)

    with pytest.raises(ToolError, match="refusing to delete"):
        os_tools.delete_path(context, ".", recursive=True)
    assert tmp_path.exists()


def test_delete_unlinks_symlink_without_touching_target(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("data", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):  # pragma: no cover - platform dependent
        pytest.skip("symlinks are not supported")

    os_tools.delete_path(_context(tmp_path), "link.txt")

    assert not link.exists()
    assert target.read_text(encoding="utf-8") == "data"
