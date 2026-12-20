"""Extensible tool layer.

Public surface:

* :mod:`harness.tools.definitions` - tool metadata and tool error types;
* :mod:`harness.tools.registry` - registration, lookup and per-agent construction;
* :mod:`harness.tools.policy` - filesystem root policy and approval interface;
* :mod:`harness.tools.audit` - structured, redacted audit trail;
* :mod:`harness.tools.os_tools` - built-in ``os.read`` (text read and directory
  listing), ``os.write`` and ``os.delete``.

The built-in tools register lazily on first registry use, so importing this
package does not import LangChain tool implementations eagerly.
"""

from __future__ import annotations

from harness.tools.audit import AuditEvent, AuditLog
from harness.tools.definitions import (
    BUILTIN_TOOL_DEFINITIONS,
    BUILTIN_TOOL_NAMES,
    PathPolicyError,
    ToolDefinition,
    ToolDeniedError,
    ToolError,
    UnknownToolError,
)
from harness.tools.policy import (
    ApprovalPolicy,
    FileSystemPolicy,
    ResolvedPath,
    ToolInvocation,
    approve_all,
    deny_all,
    require_approval,
)
from harness.tools.registry import (
    ToolContext,
    available_tools,
    build_agent_tools,
    build_tool,
    build_tools,
    get_tool_definition,
    register_tool,
)

__all__ = [
    "BUILTIN_TOOL_DEFINITIONS",
    "BUILTIN_TOOL_NAMES",
    "ApprovalPolicy",
    "AuditEvent",
    "AuditLog",
    "FileSystemPolicy",
    "PathPolicyError",
    "ResolvedPath",
    "ToolContext",
    "ToolDefinition",
    "ToolDeniedError",
    "ToolError",
    "ToolInvocation",
    "UnknownToolError",
    "approve_all",
    "available_tools",
    "build_agent_tools",
    "build_tool",
    "build_tools",
    "deny_all",
    "get_tool_definition",
    "register_tool",
    "require_approval",
]
