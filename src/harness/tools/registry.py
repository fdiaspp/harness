"""Tool registry and per-agent tool construction.

The registry is the extension point: register a :class:`ToolDefinition` together
with a factory that turns a :class:`ToolContext` (filesystem policy, audit log,
approval policy) into a LangChain ``BaseTool``. Configuration only refers to tool
names, so adding a tool never touches the CLI or the graph.

Built-in tools register lazily on first registry use to keep import cycles out of
the package initialisation.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.tools import BaseTool

from harness.tools.audit import AuditLog
from harness.tools.definitions import ToolDefinition, UnknownToolError
from harness.tools.policy import ApprovalPolicy, FileSystemPolicy, deny_all

logger = logging.getLogger(__name__)

ToolFactory = Callable[["ToolContext"], BaseTool]


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Runtime dependencies handed to every tool factory."""

    policy: FileSystemPolicy = field(default_factory=FileSystemPolicy)
    audit: AuditLog = field(default_factory=AuditLog)
    approval: ApprovalPolicy = deny_all


_factories: dict[str, tuple[ToolDefinition, ToolFactory]] = {}
_builtins_loaded = False


def register_tool(definition: ToolDefinition) -> Callable[[ToolFactory], ToolFactory]:
    """Register a factory for ``definition`` (usable as a decorator)."""

    def decorator(factory: ToolFactory) -> ToolFactory:
        if definition.name in _factories:
            raise ValueError(f"duplicate tool name: {definition.name}")
        _factories[definition.name] = (definition, factory)
        return factory

    return decorator


def available_tools() -> tuple[str, ...]:
    """Return every registered tool name, sorted."""

    _load_builtins()
    return tuple(sorted(_factories))


def get_tool_definition(name: str) -> ToolDefinition:
    """Return the definition registered for ``name``."""

    _load_builtins()
    try:
        return _factories[name][0]
    except KeyError as exc:
        available = ", ".join(available_tools()) or "(none)"
        raise UnknownToolError(f"unknown tool '{name}'; available tools: {available}") from exc


def build_tool(name: str, context: ToolContext) -> BaseTool:
    """Instantiate one registered tool with ``context``."""

    definition = get_tool_definition(name)
    factory = _factories[name][1]
    tool = factory(context)
    if tool.name != definition.name:  # defensive: metadata and factory must agree
        raise UnknownToolError(f"tool factory for '{definition.name}' produced '{tool.name}'")
    return tool


def build_tools(
    names: Iterable[str],
    context: ToolContext,
) -> tuple[BaseTool, ...]:
    """Instantiate every named tool in order."""

    return tuple(build_tool(name, context) for name in names)


def build_agent_tools(
    tool_names: Sequence[str],
    *,
    allowed_roots: Sequence[str | Path] = (),
    approval: ApprovalPolicy = deny_all,
    audit: AuditLog | None = None,
    base_dir: str | Path | None = None,
) -> tuple[BaseTool, ...]:
    """Build the tool list for one agent from its YAML allowlist.

    ``approval`` defaults to :func:`harness.tools.policy.deny_all`, so destructive
    tools refuse to run until a host injects an approver.
    """

    if not tool_names:
        return ()
    context = ToolContext(
        policy=FileSystemPolicy(allowed_roots, base_dir=base_dir),
        audit=AuditLog() if audit is None else audit,
        approval=approval,
    )
    tools = build_tools(tool_names, context)
    logger.debug("built tools: %s", ", ".join(tool.name for tool in tools))
    return tools


def reset_tool_registry() -> None:
    """Test helper: forget custom registrations and restore the built-ins."""

    global _builtins_loaded
    from harness.tools import os_tools

    _factories.clear()
    importlib.reload(os_tools)
    _builtins_loaded = True


def _load_builtins() -> None:
    global _builtins_loaded
    if _builtins_loaded:
        return
    # Import for its registration side effects; kept out of module import time.
    from harness.tools import os_tools  # noqa: F401  # pyright: ignore[reportUnusedImport]

    _builtins_loaded = True
