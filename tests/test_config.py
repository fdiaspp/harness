"""Tests for environment driven configuration."""

from __future__ import annotations

import pytest

from harness.config import (
    DEFAULT_HISTORY_LIMIT,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_RECURSION_LIMIT,
    DEFAULT_SYSTEM_PROMPT,
    ConfigurationError,
    Settings,
    load_settings,
)


def test_defaults_are_applied_when_env_is_empty() -> None:
    settings = load_settings({})

    assert settings.provider == DEFAULT_PROVIDER == "ollama"
    assert settings.model == DEFAULT_MODEL
    assert settings.temperature is None
    assert settings.system_prompt == DEFAULT_SYSTEM_PROMPT
    assert settings.log_level == "INFO"
    assert settings.history_limit == DEFAULT_HISTORY_LIMIT
    assert settings.recursion_limit == DEFAULT_RECURSION_LIMIT


def test_env_vars_override_defaults() -> None:
    settings = load_settings(
        {
            "HARNESS_PROVIDER": "OLLAMA",
            "HARNESS_MODEL": "qwen3:8b",
            "HARNESS_TEMPERATURE": "0.2",
            "HARNESS_SYSTEM_PROMPT": "Be terse.",
            "HARNESS_LOG_LEVEL": "debug",
            "HARNESS_HISTORY_LIMIT": "10",
            "HARNESS_RECURSION_LIMIT": "5",
        }
    )

    assert settings == Settings(
        provider="ollama",
        model="qwen3:8b",
        temperature=0.2,
        system_prompt="Be terse.",
        log_level="DEBUG",
        history_limit=10,
        recursion_limit=5,
    )


def test_blank_values_fall_back_to_defaults() -> None:
    settings = load_settings(
        {"HARNESS_PROVIDER": "  ", "HARNESS_MODEL": "   ", "HARNESS_LOG_LEVEL": ""}
    )

    assert settings.provider == DEFAULT_PROVIDER
    assert settings.model == DEFAULT_MODEL
    assert settings.log_level == "INFO"


def test_history_limit_zero_means_unlimited() -> None:
    assert load_settings({"HARNESS_HISTORY_LIMIT": "0"}).history_limit == 0


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"HARNESS_TEMPERATURE": "hot"}, "HARNESS_TEMPERATURE must be a number"),
        ({"HARNESS_HISTORY_LIMIT": "many"}, "HARNESS_HISTORY_LIMIT must be an integer"),
        ({"HARNESS_LOG_LEVEL": "LOUD"}, "log level must be one of"),
        ({"HARNESS_TEMPERATURE": "9"}, "temperature must be between"),
        ({"HARNESS_HISTORY_LIMIT": "-1"}, "history limit must be"),
        ({"HARNESS_RECURSION_LIMIT": "1"}, "recursion limit must be at least 2"),
        ({"HARNESS_PROVIDER": "Ollama Cloud"}, "provider must be a lowercase identifier"),
    ],
)
def test_invalid_values_raise_configuration_error(env: dict[str, str], expected: str) -> None:
    with pytest.raises(ConfigurationError, match=expected):
        load_settings(env)


def test_settings_validation_runs_without_environment() -> None:
    with pytest.raises(ConfigurationError, match="model must be a non-empty"):
        Settings(model="")


def test_model_names_may_contain_tags_and_colons() -> None:
    # Ollama tags such as ``qwen3:8b`` are model names, not provider prefixes.
    assert load_settings({"HARNESS_MODEL": "qwen3:8b"}).model == "qwen3:8b"


def test_model_names_must_not_contain_whitespace() -> None:
    with pytest.raises(ConfigurationError, match="must not contain whitespace"):
        load_settings({"HARNESS_MODEL": "two models"})
