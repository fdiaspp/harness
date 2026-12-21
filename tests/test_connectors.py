"""Tests for the LLM connector layer.

Everything here is offline: provider SDKs are replaced by recording fakes and no
Ollama server (or any other network endpoint) is contacted.
"""

from __future__ import annotations

from typing import Any

import pytest

from fake_model import FakeChatModel
from harness import models
from harness.config import ConfigurationError, Settings
from harness.connectors import (
    DEFAULT_OLLAMA_HOST,
    OLLAMA_HOST_ENV,
    OllamaConnector,
    UnknownProviderError,
    available_providers,
    get_connector,
)


class RecordingChatOllama:
    """Stand-in for ``langchain_ollama.ChatOllama`` capturing constructor kwargs."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


@pytest.fixture
def recording_chat_ollama(monkeypatch: pytest.MonkeyPatch) -> list[RecordingChatOllama]:
    """Replace the Ollama SDK class and return the instances created."""

    created: list[RecordingChatOllama] = []

    def factory(**kwargs: Any) -> RecordingChatOllama:
        instance = RecordingChatOllama(**kwargs)
        created.append(instance)
        return instance

    monkeypatch.setattr("langchain_ollama.ChatOllama", factory)
    return created


def test_ollama_is_the_default_registered_provider() -> None:
    assert "ollama" in available_providers()
    assert isinstance(get_connector("ollama"), OllamaConnector)


def test_get_connector_is_case_insensitive() -> None:
    assert isinstance(get_connector(" OLLAMA "), OllamaConnector)


def test_get_connector_rejects_unknown_provider() -> None:
    with pytest.raises(UnknownProviderError) as excinfo:
        get_connector("nope")

    message = str(excinfo.value)
    assert "nope" in message
    assert "ollama" in message


def test_ollama_host_defaults_when_environment_is_unset() -> None:
    assert OllamaConnector().host == DEFAULT_OLLAMA_HOST


def test_ollama_host_is_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OLLAMA_HOST_ENV, "http://gpu-box:11434/")

    assert OllamaConnector().host == "http://gpu-box:11434"


@pytest.mark.parametrize(
    ("configured_host", "expected_host"),
    [
        ("localhost:11434", "http://localhost:11434"),
        ("10.0.0.2:11434/", "http://10.0.0.2:11434"),
        ("  localhost:11434  ", "http://localhost:11434"),
    ],
)
def test_ollama_host_adds_http_for_bare_environment_host(
    monkeypatch: pytest.MonkeyPatch, configured_host: str, expected_host: str
) -> None:
    monkeypatch.setenv(OLLAMA_HOST_ENV, configured_host)

    assert OllamaConnector().host == expected_host


def test_blank_ollama_host_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OLLAMA_HOST_ENV, "   ")

    assert OllamaConnector().host == DEFAULT_OLLAMA_HOST


def test_connector_reads_the_host_on_each_build(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_connector("ollama").host == DEFAULT_OLLAMA_HOST

    monkeypatch.setenv(OLLAMA_HOST_ENV, "http://remote:11434")

    assert get_connector("ollama").host == "http://remote:11434"


@pytest.mark.parametrize(
    "host",
    [
        "ftp://localhost:11434",
        "ftp:localhost:11434",
        "http://",
        "not a url",
        "http://localhost:abc",
        "http://[::1",
        "http://user:secret@localhost:11434",
    ],
)
def test_invalid_ollama_host_is_rejected(host: str) -> None:
    with pytest.raises(ConfigurationError, match="OLLAMA_HOST must be an http"):
        OllamaConnector(host)


def test_ollama_connector_passes_model_host_and_temperature(
    recording_chat_ollama: list[RecordingChatOllama],
) -> None:
    model = OllamaConnector("http://localhost:11434").create_chat_model("qwen3:8b", temperature=0.2)

    assert isinstance(model, RecordingChatOllama)
    assert model.kwargs == {
        "model": "qwen3:8b",
        "base_url": "http://localhost:11434",
        "temperature": 0.2,
    }


def test_temperature_is_omitted_when_not_configured(
    recording_chat_ollama: list[RecordingChatOllama],
) -> None:
    OllamaConnector().create_chat_model("llama3.2")

    assert recording_chat_ollama[0].kwargs == {
        "model": "llama3.2",
        "base_url": DEFAULT_OLLAMA_HOST,
    }


def test_ollama_connector_uses_the_configured_host(
    monkeypatch: pytest.MonkeyPatch, recording_chat_ollama: list[RecordingChatOllama]
) -> None:
    monkeypatch.setenv(OLLAMA_HOST_ENV, "https://ollama.internal:443")

    get_connector("ollama").create_chat_model("llama3.2")

    assert recording_chat_ollama[0].kwargs["base_url"] == "https://ollama.internal:443"


def test_create_chat_model_delegates_to_the_selected_connector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = FakeChatModel()
    seen: dict[str, Any] = {}

    class StubConnector:
        name = "stub"

        def create_chat_model(
            self, model: str, *, temperature: float | None = None
        ) -> FakeChatModel:
            seen.update(model=model, temperature=temperature)
            return fake_model

    monkeypatch.setattr(models, "get_connector", lambda provider: StubConnector())

    settings = Settings(provider="stub", model="any-model", temperature=0.5)

    assert models.create_chat_model(settings) is fake_model
    assert seen == {"model": "any-model", "temperature": 0.5}


def test_create_chat_model_rejects_non_chat_models(monkeypatch: pytest.MonkeyPatch) -> None:
    class NotAModel:
        def create_chat_model(self, model: str, *, temperature: float | None = None) -> object:
            return object()

    monkeypatch.setattr(models, "get_connector", lambda provider: NotAModel())

    with pytest.raises(TypeError, match="not a chat model"):
        models.create_chat_model(Settings())


def test_create_chat_model_uses_ollama_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def factory(**kwargs: Any) -> FakeChatModel:
        captured.update(kwargs)
        return FakeChatModel()

    monkeypatch.setattr("langchain_ollama.ChatOllama", factory)

    model = models.create_chat_model(Settings(model="qwen3:8b", temperature=0.1))

    assert isinstance(model, FakeChatModel)
    assert captured == {
        "model": "qwen3:8b",
        "base_url": DEFAULT_OLLAMA_HOST,
        "temperature": 0.1,
    }


def test_create_chat_model_rejects_unknown_provider() -> None:
    with pytest.raises(UnknownProviderError, match="nope"):
        models.create_chat_model(Settings(provider="nope"))
