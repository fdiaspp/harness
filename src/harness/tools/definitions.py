"""Declarative metadata and error types for the tool layer.

A :class:`ToolDefinition` describes a tool independently of its implementation:
the registry maps a definition name to a factory, and configuration validates
allowlisted names against these definitions without importing tool code. This is
what keeps YAML validation cheap and tool implementations replaceable.
"""

from __future__ import annotations

from dataclasses import dataclass


class ToolError(ValueError):
    """Base class for every expected, user-facing tool failure."""


class UnknownToolError(ToolError):
    """Raised when a tool name is not registered."""


class ToolDeniedError(ToolError):
    """Raised when a destructive tool call is not approved."""


class PathPolicyError(ToolError):
    """Raised when a path escapes the filesystem policy."""


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Static description of a tool exposed to agents."""

    name: str
    description: str
    destructive: bool = False
    requires_approval: bool = False
    requires_filesystem: bool = False


OS_READ = ToolDefinition(
    name="os.read",
    description=(
        "Read a UTF-8 text file inside the agent's allowed filesystem roots and "
        "return its contents. With mode='list', list the directory at the path "
        "instead: the result is a header line plus one 'dir', 'file', 'link' or "
        "'other' line per entry, sorted by name and capped by max_entries. "
        "Listing never follows symlinks."
    ),
    requires_filesystem=True,
)

OS_WRITE = ToolDefinition(
    name="os.write",
    description=(
        "Create or overwrite a UTF-8 text file inside the agent's allowed "
        "filesystem roots. Returns a short summary of the write."
    ),
    requires_filesystem=True,
)

OS_DELETE = ToolDefinition(
    name="os.delete",
    description=(
        "Delete a file or, with recursive=true, a directory tree inside the "
        "agent's allowed filesystem roots. Destructive: every call requires "
        "explicit approval from the host approval policy."
    ),
    destructive=True,
    requires_approval=True,
    requires_filesystem=True,
)

BUILTIN_TOOL_DEFINITIONS: tuple[ToolDefinition, ...] = (OS_READ, OS_WRITE, OS_DELETE)
BUILTIN_TOOL_NAMES: tuple[str, ...] = tuple(
    definition.name for definition in BUILTIN_TOOL_DEFINITIONS
)
