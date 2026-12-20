"""Filesystem path policy and the approval interface for destructive tools.

Two independent questions are answered here:

* *Where may a tool touch the filesystem?* :class:`FileSystemPolicy` resolves a
  user-supplied path and fails closed unless both the lexical path and its
  canonical (symlink-resolved) form stay inside an allowlisted root.
* *May a destructive call proceed?* :data:`ApprovalPolicy` is an explicit
  callable. The default, :func:`deny_all`, refuses every request, so an
  unwired harness can never delete data silently.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from harness.tools.definitions import PathPolicyError, ToolDeniedError


@dataclass(frozen=True, slots=True)
class ToolInvocation:
    """A single tool call presented to an approval policy."""

    tool: str
    arguments: Mapping[str, object] = field(default_factory=dict)
    destructive: bool = False
    reason: str = ""


ApprovalPolicy = Callable[[ToolInvocation], bool]
"""Return ``True`` to approve a tool invocation, ``False`` to deny it."""


def deny_all(invocation: ToolInvocation) -> bool:
    """Default approval policy: refuse every destructive call."""

    return False


def approve_all(invocation: ToolInvocation) -> bool:
    """Approve every call; intended for tests and trusted automation only."""

    return True


def require_approval(policy: ApprovalPolicy | None, invocation: ToolInvocation) -> None:
    """Raise :class:`ToolDeniedError` unless ``policy`` explicitly approves."""

    if policy is None:
        raise ToolDeniedError(
            f"{invocation.tool} requires approval, but no approval policy is configured"
        )
    try:
        approved = policy(invocation)
    except Exception as exc:  # a broken policy must fail closed, never open
        raise ToolDeniedError(f"approval policy failed for {invocation.tool}: {exc}") from exc
    if not approved:
        raise ToolDeniedError(f"{invocation.tool} was denied by the approval policy")


@dataclass(frozen=True, slots=True)
class ResolvedPath:
    """A validated path: the lexical target plus its canonical form."""

    lexical: Path
    real: Path


@dataclass(frozen=True, slots=True, init=False)
class FileSystemPolicy:
    """Allowlist of filesystem roots used by every ``os.*`` tool."""

    roots: tuple[Path, ...]
    root_lexicals: tuple[Path, ...]
    base_dir: Path

    def __init__(
        self,
        allowed_roots: Sequence[str | Path] = (),
        *,
        base_dir: str | Path | None = None,
    ) -> None:
        base = Path.cwd() if base_dir is None else Path(base_dir).expanduser()
        if not base.is_absolute():
            base = Path.cwd() / base
        base = Path(os.path.normpath(base))

        roots: list[Path] = []
        lexicals: list[Path] = []
        for raw in allowed_roots:
            text = os.fspath(raw).strip()
            if not text:
                raise PathPolicyError("filesystem root must be a non-empty path")
            if "\x00" in text:
                raise PathPolicyError("filesystem root must not contain null bytes")
            candidate = Path(text).expanduser()
            if not candidate.is_absolute():
                candidate = base / candidate
            lexical = Path(os.path.normpath(candidate))
            real = lexical.resolve(strict=False)
            if lexical not in lexicals:
                lexicals.append(lexical)
            if real not in roots:
                roots.append(real)

        object.__setattr__(self, "roots", tuple(roots))
        object.__setattr__(self, "root_lexicals", tuple(lexicals))
        object.__setattr__(self, "base_dir", base)

    @property
    def configured(self) -> bool:
        """Whether at least one root is allowlisted."""

        return bool(self.root_lexicals)

    def resolve(self, path: str | Path) -> ResolvedPath:
        """Resolve ``path`` and fail closed when it leaves the allowlisted roots."""

        raw = os.fspath(path)
        if not isinstance(raw, str):
            raise PathPolicyError("path must be a string")
        text = raw.strip()
        if not text:
            raise PathPolicyError("path must be a non-empty string")
        if "\x00" in text:
            raise PathPolicyError("path must not contain null bytes")
        if ".." in Path(text).parts:
            raise PathPolicyError(
                "path is outside the allowed filesystem roots (parent traversal is not allowed)"
            )
        if not self.configured:
            raise PathPolicyError("no filesystem roots are allowlisted for this agent")

        candidate = Path(text).expanduser()
        if not candidate.is_absolute():
            candidate = self.base_dir / candidate
        lexical = Path(os.path.normpath(candidate))
        real = lexical.resolve(strict=False)

        if not (_within(lexical, self.root_lexicals) and _within(real, self.roots)):
            raise PathPolicyError(f"path '{text}' is outside the allowed filesystem roots")
        return ResolvedPath(lexical=lexical, real=real)

    def ensure_deletable(self, resolved: ResolvedPath) -> None:
        """Refuse to delete an allowlisted root itself (fail closed)."""

        if any(resolved.real == root for root in self.roots) or any(
            resolved.lexical == root for root in self.root_lexicals
        ):
            raise PathPolicyError("refusing to delete an allowed filesystem root")


def _within(path: Path, roots: tuple[Path, ...]) -> bool:
    return any(path == root or path.is_relative_to(root) for root in roots)


def __getattr__(name: str) -> object:
    """Lazily expose ToolContext without creating a registry import cycle."""

    if name == "ToolContext":
        from harness.tools.registry import ToolContext

        return ToolContext
    raise AttributeError(name)
