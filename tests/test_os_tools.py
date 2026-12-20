"""Tests for os.read (text and directory listing), os.write and os.delete."""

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

    with pytest.raises(ToolError, match="directory") as excinfo:
        os_tools.read_text(_context(tmp_path), "folder")
    assert "mode='list'" in str(excinfo.value)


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


def test_read_path_defaults_to_text_mode(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("plain", encoding="utf-8")

    assert os_tools.read_path(_context(tmp_path), "notes.txt") == "plain"


def test_read_path_rejects_unknown_mode(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("plain", encoding="utf-8")
    context = _context(tmp_path)

    with pytest.raises(ToolError, match="mode must be one of") as excinfo:
        os_tools.read_path(context, "notes.txt", mode="browse")
    assert "text" in str(excinfo.value)
    assert "list" in str(excinfo.value)
    assert context.audit.events[-1].outcome == FAILED
    assert context.audit.events[-1].action == "read"


def test_read_path_rejects_non_string_mode(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="mode must be one of"):
        os_tools.read_path(_context(tmp_path), "notes.txt", mode=1)  # type: ignore[arg-type]


def test_list_returns_sorted_entries_with_kinds(tmp_path: Path) -> None:
    (tmp_path / "zeta.txt").write_text("0123456789", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("olá", encoding="utf-8")
    (tmp_path / "alpha").mkdir()
    context = _context(tmp_path)

    text = os_tools.read_path(context, ".", mode="list")

    assert text.splitlines() == [
        ".: 3 entries",
        "dir   alpha",
        "file  notes.txt (4 bytes)",
        "file  zeta.txt (10 bytes)",
    ]
    assert context.audit.events[-1].tool == "os.read"
    assert context.audit.events[-1].action == "list"
    assert context.audit.events[-1].outcome == SUCCEEDED
    assert context.audit.events[-1].detail == "3 entries"


def test_list_returns_an_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    assert os_tools.list_directory(_context(tmp_path), "empty") == "empty: 0 entries"


def test_list_escapes_control_characters_in_names(tmp_path: Path) -> None:
    (tmp_path / "evil\nname.txt").write_text("x", encoding="utf-8")

    text = os_tools.list_directory(_context(tmp_path), ".")

    assert text.splitlines() == [
        ".: 1 entries",
        "file  evil\\x0aname.txt (1 byte)",
    ]


def test_list_reports_symlinks_without_following_them(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    (root / "target.txt").write_text("inside", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    try:
        (root / "link.txt").symlink_to("target.txt")
        (root / "escape").symlink_to(outside)
    except (OSError, NotImplementedError):  # pragma: no cover - platform dependent
        pytest.skip("symlinks are not supported")

    text = os_tools.list_directory(_context(root), ".")

    lines = text.splitlines()
    assert lines[0] == ".: 3 entries"
    assert f"link  escape -> {outside}" in lines
    assert "link  link.txt -> target.txt" in lines
    assert "file  target.txt (6 bytes)" in lines
    assert "secret.txt" not in text


def test_list_rejects_symlinked_directory_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    try:
        (root / "escape").symlink_to(outside)
    except (OSError, NotImplementedError):  # pragma: no cover - platform dependent
        pytest.skip("symlinks are not supported")
    context = _context(root)

    with pytest.raises(ToolError, match="outside the allowed filesystem roots"):
        os_tools.list_directory(context, "escape")
    assert context.audit.events[-1].outcome == FAILED


def test_list_accepts_a_symlink_inside_the_root(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    sub = root / "sub"
    sub.mkdir(parents=True)
    (sub / "inner.txt").write_text("data", encoding="utf-8")
    try:
        (root / "alias").symlink_to(sub)
    except (OSError, NotImplementedError):  # pragma: no cover - platform dependent
        pytest.skip("symlinks are not supported")

    text = os_tools.list_directory(_context(root), "alias")

    assert text.splitlines() == ["alias: 1 entries", "file  inner.txt (4 bytes)"]


def test_list_rejects_missing_path(tmp_path: Path) -> None:
    context = _context(tmp_path)

    with pytest.raises(ToolError, match="does not exist"):
        os_tools.list_directory(context, "missing")
    assert context.audit.events[-1].outcome == FAILED


def test_list_rejects_a_file_path(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("data", encoding="utf-8")

    with pytest.raises(ToolError, match="not a directory"):
        os_tools.list_directory(_context(tmp_path), "notes.txt")


def test_list_rejects_paths_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ToolError, match="outside the allowed filesystem roots"):
        os_tools.list_directory(_context(root), str(outside))
    with pytest.raises(ToolError, match="parent traversal"):
        os_tools.list_directory(_context(root), "../outside")


def test_list_truncates_at_max_entries(tmp_path: Path) -> None:
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    context = _context(tmp_path)

    text = os_tools.read_path(context, ".", mode="list", max_entries=2)

    assert text.splitlines() == [
        ".: 2 of 3 entries (truncated)",
        "file  a.txt (1 byte)",
        "file  b.txt (1 byte)",
    ]
    assert context.audit.events[-1].detail == "2 of 3 entries"


@pytest.mark.parametrize("max_entries", [0, -1, True, 20_000])
def test_list_rejects_invalid_max_entries(tmp_path: Path, max_entries: object) -> None:
    with pytest.raises(ToolError, match="max_entries"):
        os_tools.list_directory(_context(tmp_path), ".", max_entries=max_entries)  # type: ignore[arg-type]


def test_list_does_not_request_approval(tmp_path: Path) -> None:
    def approver(invocation: object) -> bool:
        raise AssertionError("listing must never ask for approval")

    os_tools.list_directory(_context(tmp_path, approval=approver), ".")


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
