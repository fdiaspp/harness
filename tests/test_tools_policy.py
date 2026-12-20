"""Tests for the filesystem path policy and the approval interface."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from harness.tools.definitions import PathPolicyError, ToolDeniedError
from harness.tools.policy import (
    FileSystemPolicy,
    ToolInvocation,
    approve_all,
    deny_all,
    require_approval,
)


def _policy(root: Path) -> FileSystemPolicy:
    return FileSystemPolicy([root], base_dir=root)


def test_resolves_relative_path_inside_root(tmp_path: Path) -> None:
    resolved = _policy(tmp_path).resolve("notes/today.txt")

    assert resolved.lexical == tmp_path / "notes" / "today.txt"
    assert resolved.real == tmp_path / "notes" / "today.txt"


def test_resolves_absolute_path_inside_root(tmp_path: Path) -> None:
    target = tmp_path / "data.txt"
    target.write_text("x", encoding="utf-8")

    assert _policy(tmp_path).resolve(target).real == target


def test_rejects_path_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()

    with pytest.raises(PathPolicyError, match="outside the allowed filesystem roots"):
        _policy(root).resolve(tmp_path / "outside.txt")


def test_rejects_parent_traversal(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    nested = root / "nested"
    nested.mkdir(parents=True)
    policy = FileSystemPolicy([root], base_dir=nested)

    with pytest.raises(PathPolicyError):
        policy.resolve("../escape.txt")
    assert policy.resolve("inside.txt").real == nested / "inside.txt"


def test_empty_policy_fails_closed(tmp_path: Path) -> None:
    policy = FileSystemPolicy()

    assert not policy.configured
    with pytest.raises(PathPolicyError, match="no filesystem roots"):
        policy.resolve(tmp_path / "file.txt")


@pytest.mark.parametrize("path", ["", "   ", "file\x00.txt"])
def test_rejects_blank_and_null_paths(tmp_path: Path, path: str) -> None:
    with pytest.raises(PathPolicyError):
        _policy(tmp_path).resolve(path)


def test_rejects_root_entries_that_are_blank() -> None:
    with pytest.raises(PathPolicyError, match="non-empty"):
        FileSystemPolicy(["  "])


def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    try:
        os.symlink(outside, root / "escape")
    except (OSError, NotImplementedError):  # pragma: no cover - platform dependent
        pytest.skip("symlinks are not supported")

    with pytest.raises(PathPolicyError, match="outside the allowed filesystem roots"):
        _policy(root).resolve("escape/secret.txt")


def test_symlink_inside_root_is_allowed(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    sub = root / "sub"
    sub.mkdir(parents=True)
    try:
        os.symlink(sub, root / "alias")
    except (OSError, NotImplementedError):  # pragma: no cover - platform dependent
        pytest.skip("symlinks are not supported")

    resolved = _policy(root).resolve("alias/file.txt")

    assert resolved.lexical == root / "alias" / "file.txt"
    assert resolved.real == sub / "file.txt"


def test_duplicate_roots_are_collapsed(tmp_path: Path) -> None:
    policy = FileSystemPolicy([tmp_path, str(tmp_path)], base_dir=tmp_path)

    assert policy.roots == (tmp_path,)
    assert policy.root_lexicals == (tmp_path,)


def test_ensure_deletable_rejects_the_root_itself(tmp_path: Path) -> None:
    policy = _policy(tmp_path)

    with pytest.raises(PathPolicyError, match="refusing to delete"):
        policy.ensure_deletable(policy.resolve("."))

    nested = tmp_path / "nested"
    nested.mkdir()
    policy.ensure_deletable(policy.resolve("nested"))


def test_approval_policies_are_explicit() -> None:
    invocation = ToolInvocation(tool="os.delete", destructive=True)

    assert deny_all(invocation) is False
    assert approve_all(invocation) is True


def test_require_approval_defaults_to_denial() -> None:
    invocation = ToolInvocation(tool="os.delete", destructive=True)

    with pytest.raises(ToolDeniedError, match="denied"):
        require_approval(deny_all, invocation)


def test_require_approval_without_policy_fails_closed() -> None:
    with pytest.raises(ToolDeniedError, match="no approval policy is configured"):
        require_approval(None, ToolInvocation(tool="os.delete", destructive=True))


def test_require_approval_accepts_explicit_approval() -> None:
    require_approval(approve_all, ToolInvocation(tool="os.delete", destructive=True))


def test_require_approval_wraps_a_broken_policy_as_denial() -> None:
    def broken(invocation: ToolInvocation) -> bool:
        raise RuntimeError("policy offline")

    with pytest.raises(ToolDeniedError, match="policy offline"):
        require_approval(broken, ToolInvocation(tool="os.delete", destructive=True))
