"""Environment driven configuration.

Every setting is read from an ``HARNESS_*`` environment variable so the same
image can be promoted across environments without code changes. Validation is
strict and fails fast with a sanitized message: configuration errors must never
leak secret values into logs or terminal output.

Provider-specific endpoints (for example ``OLLAMA_HOST``) are deliberately not
part of :class:`Settings`: each connector reads its own environment when a model
is built, so the settings stay provider agnostic.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

ENV_PREFIX = "HARNESS_"

DEFAULT_PROVIDER = "ollama"
# Fallback only: the model is always operator-selectable through HARNESS_MODEL.
DEFAULT_MODEL = "qwen3:8b"
DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, helpful orchestrator agent. Understand the user's goal, "
    "answer directly when you can, and ask a focused clarifying question when the "
    "request is ambiguous. Keep replies short and actionable."
)
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_HISTORY_LIMIT = 40
DEFAULT_RECURSION_LIMIT = 25

VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

# Provider names map to connector registry keys: lowercase identifiers only.
_PROVIDER_PATTERN = re.compile(r"[a-z][a-z0-9_-]*")


class ConfigurationError(ValueError):
    """Raised when an environment variable holds an invalid value."""


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime settings."""

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    temperature: float | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    log_level: str = DEFAULT_LOG_LEVEL
    history_limit: int = DEFAULT_HISTORY_LIMIT
    recursion_limit: int = DEFAULT_RECURSION_LIMIT

    def __post_init__(self) -> None:
        if not _PROVIDER_PATTERN.fullmatch(self.provider):
            raise ConfigurationError("provider must be a lowercase identifier such as 'ollama'")
        if not self.model.strip():
            raise ConfigurationError("model must be a non-empty model name")
        if any(char.isspace() for char in self.model):
            raise ConfigurationError("model must not contain whitespace")
        if self.temperature is not None and not 0.0 <= self.temperature <= 2.0:
            raise ConfigurationError("temperature must be between 0.0 and 2.0")
        if self.log_level not in VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(VALID_LOG_LEVELS))
            raise ConfigurationError(f"log level must be one of: {allowed}")
        if self.history_limit < 0:
            raise ConfigurationError("history limit must be 0 (unlimited) or greater")
        if self.recursion_limit < 2:
            raise ConfigurationError("recursion limit must be at least 2")


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Build :class:`Settings` from the environment, validating each value."""

    env = os.environ if environ is None else environ

    raw_temperature = _read(env, "TEMPERATURE")
    temperature = None if raw_temperature is None else _parse_float("TEMPERATURE", raw_temperature)

    raw_prompt = _read(env, "SYSTEM_PROMPT")

    return Settings(
        provider=(_read(env, "PROVIDER") or DEFAULT_PROVIDER).lower(),
        model=_read(env, "MODEL") or DEFAULT_MODEL,
        temperature=temperature,
        system_prompt=DEFAULT_SYSTEM_PROMPT if raw_prompt is None else raw_prompt,
        log_level=(_read(env, "LOG_LEVEL") or DEFAULT_LOG_LEVEL).upper(),
        history_limit=_parse_int(
            "HISTORY_LIMIT", _read(env, "HISTORY_LIMIT"), DEFAULT_HISTORY_LIMIT
        ),
        recursion_limit=_parse_int(
            "RECURSION_LIMIT", _read(env, "RECURSION_LIMIT"), DEFAULT_RECURSION_LIMIT
        ),
    )


def _read(env: Mapping[str, str], name: str) -> str | None:
    """Return a trimmed value, treating empty strings as unset."""

    value = env.get(f"{ENV_PREFIX}{name}")
    if value is None:
        return None
    value = value.strip()
    return value or None


def _parse_float(name: str, raw: str) -> float:
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{ENV_PREFIX}{name} must be a number") from exc


def _parse_int(name: str, raw: str | None, default: int) -> int:
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{ENV_PREFIX}{name} must be an integer") from exc
