"""Tests for the tool registry and tool construction."""

from __future__ import annotations

import pytest
from langchain_core.tools import BaseTool, StructuredTool

from harness.tools import (
    BUILTIN_TOOL_NAMES,
    FileSystemPolicy,
    ToolContext,
    ToolDefinition,
    ToolDeniedError,
    UnknownToolError,
    available_tools,
    build_agent_tools,
    build_tool,
    build_tools,
    get_tool_definition,
    register_tool,
)
from harness.tools.registry import reset_tool_registry


def test_builtin_tools_are_registered() -> None:
    assert set(BUILTIN_TOOL_NAMES) <= set(available_tools())
    assert available_tools() == tuple(sorted(available_tools()))


def test_builtin_definitions_describe_destructive_behaviour() -> None:
    read = get_tool_definition("os.read")
    write = get_tool_definition("os.write")
    delete = get_tool_definition("os.delete")

    assert read.requires_filesystem and not read.destructive
    assert write.requires_filesystem and not write.destructive
    assert delete.requires_filesystem
    assert delete.destructive
    assert delete.requires_approval


def test_unknown_tool_error_lists_available_tools() -> None:
    with pytest.raises(UnknownToolError, match="unknown tool 'nope'") as excinfo:
        get_tool_definition("nope")

    message = str(excinfo.value)
    assert "os.read" in message
    assert "os.delete" in message


def test_build_tools_returns_named_tools(tmp_path) -> None:
    context = ToolContext(policy=FileSystemPolicy([tmp_path], base_dir=tmp_path))

    tools = build_tools(["os.write", "os.read"], context)

    assert [tool.name for tool in tools] == ["os.write", "os.read"]
    assert all(isinstance(tool, BaseTool) for tool in tools)


def test_build_tool_is_unknown_for_unregistered_name(tmp_path) -> None:
    context = ToolContext(policy=FileSystemPolicy([tmp_path], base_dir=tmp_path))

    with pytest.raises(UnknownToolError):
        build_tool("missing.tool", context)


def test_read_tool_exposes_both_modes(tmp_path) -> None:
    (tmp_path / "notes.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "folder").mkdir()
    context = ToolContext(policy=FileSystemPolicy([tmp_path], base_dir=tmp_path))

    tool = build_tool("os.read", context)

    assert tool.args["mode"]["enum"] == ["text", "list"]
    assert tool.args["mode"]["default"] == "text"
    assert tool.args["max_entries"]["default"] == 1000
    assert tool.invoke({"path": "notes.txt"}) == "hi"
    assert tool.invoke({"path": "folder", "mode": "list"}) == "folder: 0 entries"


def test_custom_tools_register_with_a_decorator(tmp_path) -> None:
    definition = ToolDefinition(name="test.echo", description="Echo the input")

    @register_tool(definition)
    def factory(context: ToolContext) -> BaseTool:
        del context

        def echo(text: str) -> str:
            return text

        return StructuredTool.from_function(
            func=echo,
            name=definition.name,
            description=definition.description,
        )

    assert get_tool_definition("test.echo") is definition
    tool = build_tool("test.echo", ToolContext())
    assert tool.invoke({"text": "hi"}) == "hi"


def test_factory_name_mismatch_is_rejected() -> None:
    definition = ToolDefinition(name="test.mismatch", description="Broken factory")

    @register_tool(definition)
    def factory(context: ToolContext) -> BaseTool:
        del context

        def echo(text: str) -> str:
            return text

        return StructuredTool.from_function(func=echo, name="test.other", description="wrong name")

    with pytest.raises(UnknownToolError, match=r"produced 'test\.other'"):
        build_tool("test.mismatch", ToolContext())


def test_build_agent_tools_is_empty_without_allowlist() -> None:
    assert build_agent_tools([]) == ()


def test_build_agent_tools_uses_default_deny_approval(tmp_path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("data", encoding="utf-8")

    tools = build_agent_tools(["os.delete"], allowed_roots=[tmp_path], base_dir=tmp_path)
    tool = tools[0]

    with pytest.raises(ToolDeniedError):
        tool.invoke({"path": "file.txt"})
    assert target.exists()


def test_reset_tool_registry_restores_builtins() -> None:
    reset_tool_registry()

    assert set(BUILTIN_TOOL_NAMES) <= set(available_tools())
