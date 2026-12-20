"""YAML-backed agent and subagent configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from harness.config import (
    DEFAULT_HISTORY_LIMIT,
    DEFAULT_LOG_LEVEL,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_RECURSION_LIMIT,
    DEFAULT_SYSTEM_PROMPT,
    ConfigurationError,
    Settings,
)
from harness.tools.definitions import UnknownToolError
from harness.tools.registry import get_tool_definition

DEFAULT_AGENT_CONFIG_DIR = Path("config/agents")
DEFAULT_AGENT_NAME = "orchestrator"


@dataclass(frozen=True, slots=True)
class AgentDefinition:
    name: str
    description: str = ""
    type: str = "agent"
    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    temperature: float | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    log_level: str = DEFAULT_LOG_LEVEL
    history_limit: int = DEFAULT_HISTORY_LIMIT
    recursion_limit: int = DEFAULT_RECURSION_LIMIT
    subagents: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    allowed_roots: tuple[str, ...] = ()

    def settings(self) -> Settings:
        return Settings(
            provider=self.provider,
            model=self.model,
            temperature=self.temperature,
            system_prompt=self.system_prompt,
            log_level=self.log_level,
            history_limit=self.history_limit,
            recursion_limit=self.recursion_limit,
        )


@dataclass(frozen=True, slots=True)
class AgentCatalog:
    agents: dict[str, AgentDefinition]

    def get(self, name: str) -> AgentDefinition:
        try:
            return self.agents[name]
        except KeyError as exc:
            available = ", ".join(sorted(self.agents)) or "(none)"
            raise ConfigurationError(
                f"unknown agent '{name}'; available agents: {available}"
            ) from exc

    @property
    def default(self) -> AgentDefinition:
        try:
            return self.agents[DEFAULT_AGENT_NAME]
        except KeyError as exc:
            raise ConfigurationError(
                f"default agent '{DEFAULT_AGENT_NAME}' is not defined"
            ) from exc


def load_agent_catalog(directory: Path = DEFAULT_AGENT_CONFIG_DIR) -> AgentCatalog:
    """Load and validate all YAML agent definitions from a directory."""

    if not directory.exists():
        raise ConfigurationError(f"agent configuration directory not found: {directory}")
    if not directory.is_dir():
        raise ConfigurationError(f"agent configuration path is not a directory: {directory}")

    paths = sorted((*directory.glob("*.yml"), *directory.glob("*.yaml")))
    if not paths:
        raise ConfigurationError(f"no YAML agent definitions found in {directory}")

    definitions: dict[str, AgentDefinition] = {}
    for path in paths:
        try:
            with path.open(encoding="utf-8") as stream:
                raw = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"invalid YAML in {path.name}: {exc}") from exc
        except OSError as exc:
            raise ConfigurationError(f"cannot read agent configuration {path}: {exc}") from exc

        definition = _parse_definition(raw, path.name)
        if definition.name in definitions:
            raise ConfigurationError(f"duplicate agent name: {definition.name}")
        definitions[definition.name] = definition

    _validate_references(definitions)
    return AgentCatalog(definitions)


def _parse_definition(raw: Any, source: str) -> AgentDefinition:
    if not isinstance(raw, dict):
        raise ConfigurationError(f"{source} must contain a YAML mapping")

    name = _required_string(raw, "name", source)
    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ConfigurationError(f"{source}: description must be a string")
    agent_type = raw.get("type", "agent")
    if agent_type not in {"agent", "subagent"}:
        raise ConfigurationError(f"{source}: type must be 'agent' or 'subagent'")

    subagents = _string_list(raw.get("subagents", []), "subagents", source)

    tools = _string_list(raw.get("tools", []), "tools", source)
    for tool_name in tools:
        try:
            get_tool_definition(tool_name)
        except UnknownToolError as exc:
            raise ConfigurationError(f"{source}: {exc}") from exc

    filesystem = raw.get("filesystem", {})
    if not isinstance(filesystem, dict):
        raise ConfigurationError(f"{source}: filesystem must be a YAML mapping")
    allowed_roots = _string_list(
        filesystem.get("allowed_roots", []), "filesystem.allowed_roots", source
    )
    filesystem_tools = [name for name in tools if get_tool_definition(name).requires_filesystem]
    if filesystem_tools and not allowed_roots:
        names = ", ".join(filesystem_tools)
        raise ConfigurationError(f"{source}: tools {names} require filesystem.allowed_roots")

    temperature = raw.get("temperature")
    if temperature is not None and not isinstance(temperature, (int, float)):
        raise ConfigurationError(f"{source}: temperature must be a number")

    values = {
        "provider": raw.get("provider", DEFAULT_PROVIDER),
        "model": raw.get("model", DEFAULT_MODEL),
        "system_prompt": raw.get("system_prompt", DEFAULT_SYSTEM_PROMPT),
        "log_level": raw.get("log_level", DEFAULT_LOG_LEVEL),
        "history_limit": raw.get("history_limit", DEFAULT_HISTORY_LIMIT),
        "recursion_limit": raw.get("recursion_limit", DEFAULT_RECURSION_LIMIT),
    }
    for field in ("provider", "model", "system_prompt", "log_level"):
        if not isinstance(values[field], str):
            raise ConfigurationError(f"{source}: {field} must be a string")
    for field in ("history_limit", "recursion_limit"):
        if not isinstance(values[field], int) or isinstance(values[field], bool):
            raise ConfigurationError(f"{source}: {field} must be an integer")

    try:
        return AgentDefinition(
            name=name,
            description=description,
            type=agent_type,
            temperature=float(temperature) if temperature is not None else None,
            subagents=subagents,
            tools=tools,
            allowed_roots=allowed_roots,
            **values,
        )
    except ConfigurationError as exc:
        raise ConfigurationError(f"{source}: {exc}") from exc


def _required_string(raw: dict[str, Any], key: str, source: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{source}: {key} must be a non-empty string")
    return value.strip()


def _string_list(value: Any, label: str, source: str) -> tuple[str, ...]:
    """Validate a YAML string list, trimming entries and dropping duplicates."""

    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ConfigurationError(f"{source}: {label} must be a list of non-empty strings")
    items = (item.strip() for item in value)
    return tuple(dict.fromkeys(items))


def _validate_references(definitions: dict[str, AgentDefinition]) -> None:
    for definition in definitions.values():
        for child in definition.subagents:
            if child not in definitions:
                raise ConfigurationError(
                    f"agent '{definition.name}' references unknown subagent '{child}'"
                )

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(name: str, path: tuple[str, ...] = ()) -> None:
        if name in visiting:
            cycle = " -> ".join((*path, name))
            raise ConfigurationError(f"cyclic subagent reference: {cycle}")
        if name in visited:
            return
        visiting.add(name)
        for child in definitions[name].subagents:
            visit(child, (*path, name))
        visiting.remove(name)
        visited.add(name)

    for name in definitions:
        visit(name)
