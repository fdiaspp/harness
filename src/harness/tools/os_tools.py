"""Filesystem tools: ``os.read``, ``os.write`` and ``os.delete``.

Every path is validated by :class:`harness.tools.policy.FileSystemPolicy` before
I/O, every outcome is audited, and deletion is destructive by definition: it
requires an explicit approval from the host-supplied
:class:`harness.tools.policy.ApprovalPolicy` (the default policy denies).
"""

from __future__ import annotations

import shutil

from langchain_core.tools import BaseTool, StructuredTool

from harness.tools.audit import DENIED, FAILED, SUCCEEDED
from harness.tools.definitions import (
    OS_DELETE,
    OS_READ,
    OS_WRITE,
    ToolDefinition,
    ToolDeniedError,
    ToolError,
)
from harness.tools.policy import ResolvedPath, ToolInvocation, require_approval
from harness.tools.registry import ToolContext, register_tool

DEFAULT_MAX_READ_BYTES = 200_000
MAX_READ_BYTES = 5_000_000


def _resolve(context: ToolContext, path: str) -> ResolvedPath:
    return context.policy.resolve(path)


def _failure(
    context: ToolContext,
    definition: ToolDefinition,
    action: str,
    path: str,
    exc: ToolError,
) -> None:
    outcome = DENIED if isinstance(exc, ToolDeniedError) else FAILED
    context.audit.record(
        tool=definition.name,
        action=action,
        outcome=outcome,
        path=str(path),
        detail=str(exc),
    )


def _success(
    context: ToolContext,
    definition: ToolDefinition,
    action: str,
    path: str,
    detail: str,
) -> None:
    context.audit.record(
        tool=definition.name,
        action=action,
        outcome=SUCCEEDED,
        path=str(path),
        detail=detail,
    )


def _os_error(action: str, path: str, exc: OSError) -> ToolError:
    reason = exc.strerror or type(exc).__name__
    return ToolError(f"cannot {action} '{path}': {reason}")


def _check_max_bytes(max_bytes: int) -> None:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise ToolError("max_bytes must be an integer")
    if not 1 <= max_bytes <= MAX_READ_BYTES:
        raise ToolError(f"max_bytes must be between 1 and {MAX_READ_BYTES}")


def read_text(
    context: ToolContext,
    path: str,
    *,
    max_bytes: int = DEFAULT_MAX_READ_BYTES,
) -> str:
    """Return a UTF-8 text file inside the policy roots."""

    try:
        _check_max_bytes(max_bytes)
        resolved = _resolve(context, path)
        if not resolved.real.exists():
            raise ToolError(f"file does not exist: {path}")
        if resolved.real.is_dir():
            raise ToolError(f"path is a directory, not a file: {path}")
        if not resolved.real.is_file():
            raise ToolError(f"path is not a regular file: {path}")
        try:
            data = resolved.real.read_bytes()
        except OSError as exc:
            raise _os_error("read", path, exc) from exc
        if len(data) > max_bytes:
            raise ToolError(f"file is larger than {max_bytes} bytes: {path}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"file is not valid UTF-8 text: {path}") from exc
    except ToolError as exc:
        _failure(context, OS_READ, "read", path, exc)
        raise

    _success(context, OS_READ, "read", path, f"{len(data)} bytes")
    return text


def write_text(
    context: ToolContext,
    path: str,
    content: str,
    *,
    create_parents: bool = False,
) -> str:
    """Create or overwrite a UTF-8 text file inside the policy roots."""

    try:
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        resolved = _resolve(context, path)
        target = resolved.real
        if target.exists() and target.is_dir():
            raise ToolError(f"path is a directory: {path}")
        parent = target.parent
        if not parent.exists():
            if not create_parents:
                raise ToolError(f"parent directory does not exist: {parent}")
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise _os_error("create parent directory of", path, exc) from exc
        try:
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise _os_error("write", path, exc) from exc
        size = len(content.encode("utf-8"))
    except ToolError as exc:
        _failure(context, OS_WRITE, "write", path, exc)
        raise

    _success(context, OS_WRITE, "write", path, f"{size} bytes")
    return f"wrote {size} bytes to {path}"


def delete_path(
    context: ToolContext,
    path: str,
    *,
    recursive: bool = False,
) -> str:
    """Delete a file, or a directory tree when ``recursive`` is true.

    Every deletion requires approval. The lexical path is removed so a symlink is
    unlinked instead of its target, and an allowlisted root can never be deleted.
    """

    try:
        resolved = _resolve(context, path)
        lexical = resolved.lexical
        if not lexical.exists() and not lexical.is_symlink():
            raise ToolError(f"path does not exist: {path}")
        context.policy.ensure_deletable(resolved)

        is_directory = lexical.is_dir() and not lexical.is_symlink()
        if is_directory and not recursive:
            raise ToolError(f"path is a directory; set recursive=true to delete it: {path}")

        invocation = ToolInvocation(
            tool=OS_DELETE.name,
            arguments={"path": path, "recursive": recursive},
            destructive=True,
            reason="recursive directory delete" if is_directory else "file or symlink delete",
        )
        require_approval(context.approval, invocation)

        try:
            if is_directory:
                entries = sum(1 for _ in lexical.rglob("*"))
                shutil.rmtree(lexical)
                detail = f"removed directory tree ({entries} entries)"
            else:
                lexical.unlink()
                detail = "removed file or symlink"
        except OSError as exc:
            raise _os_error("delete", path, exc) from exc
    except ToolError as exc:
        _failure(context, OS_DELETE, "delete", path, exc)
        raise

    _success(context, OS_DELETE, "delete", path, detail)
    return f"deleted {path}: {detail}"


@register_tool(OS_READ)
def _build_read_tool(context: ToolContext) -> BaseTool:
    def read(path: str, max_bytes: int = DEFAULT_MAX_READ_BYTES) -> str:
        return read_text(context, path, max_bytes=max_bytes)

    return StructuredTool.from_function(
        func=read,
        name=OS_READ.name,
        description=OS_READ.description,
    )


@register_tool(OS_WRITE)
def _build_write_tool(context: ToolContext) -> BaseTool:
    def write(path: str, content: str, create_parents: bool = False) -> str:
        return write_text(context, path, content, create_parents=create_parents)

    return StructuredTool.from_function(
        func=write,
        name=OS_WRITE.name,
        description=OS_WRITE.description,
    )


@register_tool(OS_DELETE)
def _build_delete_tool(context: ToolContext) -> BaseTool:
    def delete(path: str, recursive: bool = False) -> str:
        return delete_path(context, path, recursive=recursive)

    return StructuredTool.from_function(
        func=delete,
        name=OS_DELETE.name,
        description=OS_DELETE.description,
    )
