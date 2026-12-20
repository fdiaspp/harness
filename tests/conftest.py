"""Shared pytest fixtures."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from fake_model import FakeChatModel

PROVIDER_CREDENTIAL_VARS = (
    "OPENAI_API_KEY",
    "OPENAI_ORG_ID",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "COHERE_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
)

# Provider endpoint variables read by connectors (no HARNESS_ prefix).
PROVIDER_ENDPOINT_VARS = ("OLLAMA_HOST",)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Guarantee tests never pick up ambient configuration or credentials."""

    for name in list(os.environ):
        if name.startswith("HARNESS_"):
            monkeypatch.delenv(name, raising=False)
    for name in (*PROVIDER_CREDENTIAL_VARS, *PROVIDER_ENDPOINT_VARS):
        monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture
def fake_model() -> FakeChatModel:
    return FakeChatModel()
