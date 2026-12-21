"""LLM connector layer: one small contract, a registry and the Ollama connector.

A connector is the only place that knows a concrete provider SDK. The rest of
the harness (CLI, agent, graph) only ever handles ``BaseChatModel`` instances,
so switching providers is a configuration change (``HARNESS_PROVIDER``) rather
than a code change.

Connectors are instantiated per model build, never at import time, so they read
provider-specific environment (for example ``OLLAMA_HOST``) when the model is
created. Provider SDKs are imported lazily inside the connector so a missing
package surfaces as a sanitized initialization error instead of a crash on
``import harness``.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import ClassVar
from urllib.parse import urlsplit

from langchain_core.language_models import BaseChatModel

from harness.config import ConfigurationError

logger = logging.getLogger(__name__)

OLLAMA_HOST_ENV = "OLLAMA_HOST"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
ALLOWED_HOST_SCHEMES = frozenset({"http", "https"})


class UnknownProviderError(ValueError):
    """Raised when the configured provider has no registered connector."""


class LLMConnector(ABC):
    """Contract implemented by every LLM provider connector.

    Implementations translate harness settings into a provider chat model; they
    must not leak provider-specific objects or configuration to callers.
    """

    name: ClassVar[str]

    @abstractmethod
    def create_chat_model(
        self,
        model: str,
        *,
        temperature: float | None = None,
    ) -> BaseChatModel:
        """Return a chat model for ``model``.

        ``temperature`` is applied only when the operator set it, so providers
        keep their own default otherwise.
        """


_CONNECTORS: dict[str, type[LLMConnector]] = {}


def register_connector(connector: type[LLMConnector]) -> type[LLMConnector]:
    """Register ``connector`` under its ``name``; usable as a class decorator."""

    name = connector.name.strip().lower()
    if not name:
        raise ValueError("connector name must be a non-empty string")
    _CONNECTORS[name] = connector
    return connector


def available_providers() -> tuple[str, ...]:
    """Return the sorted names of every registered provider."""

    return tuple(sorted(_CONNECTORS))


def get_connector(provider: str) -> LLMConnector:
    """Instantiate the connector registered for ``provider``.

    Raises :class:`UnknownProviderError` listing the registered providers; the
    message never echoes configuration values other than the provider name.
    """

    connector = _CONNECTORS.get(provider.strip().lower())
    if connector is None:
        available = ", ".join(available_providers()) or "none"
        raise UnknownProviderError(
            f"unknown LLM provider {provider.strip()!r}; available providers: {available}"
        )
    return connector()


@register_connector
class OllamaConnector(LLMConnector):
    """Connector for a local or remote `Ollama <https://ollama.com>`_ server."""

    name = "ollama"

    def __init__(self, host: str | None = None) -> None:
        raw_host = os.environ.get(OLLAMA_HOST_ENV) if host is None else host
        self._host = _validate_host(raw_host)

    @property
    def host(self) -> str:
        """Base URL used for requests to the Ollama server."""

        return self._host

    def create_chat_model(
        self,
        model: str,
        *,
        temperature: float | None = None,
    ) -> BaseChatModel:
        # Imported here so the harness imports without the provider SDK and a
        # missing package becomes a sanitized initialization error.
        from langchain_ollama import ChatOllama

        kwargs: dict[str, object] = {"model": model, "base_url": self._host}
        if temperature is not None:
            kwargs["temperature"] = temperature

        logger.debug("creating Ollama chat model %s (base_url=%s)", model, self._host)
        return ChatOllama(**kwargs)


def _validate_host(raw: str | None) -> str:
    """Return a normalized base URL, or raise :class:`ConfigurationError`.

    Embedded credentials (``http://user:pass@host``) are rejected so the base URL
    can be logged at ``DEBUG`` without leaking secrets.
    """

    host = (raw or "").strip().rstrip("/")
    if not host:
        return DEFAULT_OLLAMA_HOST

    # Ollama commonly documents OLLAMA_HOST as host:port. Treat that form as
    # HTTP, while preserving explicit schemes so unsupported or malformed URLs
    # continue through validation unchanged.
    if "://" not in host and not _has_explicit_scheme(host):
        host = f"http://{host}"

    if not _is_http_url(host):
        raise ConfigurationError(
            f"{OLLAMA_HOST_ENV} must be an http(s) URL such as {DEFAULT_OLLAMA_HOST}"
        )
    return host


def _has_explicit_scheme(value: str) -> bool:
    """Return whether ``value`` begins with a URI scheme rather than host:port."""

    if value.startswith("["):
        return False
    _, separator, remainder = value.partition(":")
    if not separator:
        return False
    # A numeric suffix is the conventional host:port form (including IPv6
    # literals); other colon forms are explicit schemes and must be validated.
    return not remainder.isdigit()


def _is_http_url(value: str) -> bool:
    if any(character.isspace() for character in value):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port  # raises ValueError for malformed ports
    except ValueError:
        return False
    return (
        parts.scheme in ALLOWED_HOST_SCHEMES
        and bool(parts.hostname)
        and parts.username is None
        and parts.password is None
    )
