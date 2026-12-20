"""Chat model construction through the connector layer.

``HARNESS_PROVIDER`` selects a connector from :mod:`harness.connectors` and
``HARNESS_MODEL`` names the model that connector should build; neither the
provider SDK nor a concrete model is hardcoded here.
"""

from __future__ import annotations

import logging

from langchain_core.language_models import BaseChatModel

from harness.config import Settings
from harness.connectors import get_connector

logger = logging.getLogger(__name__)


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Create the chat model described by ``settings``.

    Provider credentials and endpoints come from the provider's own environment
    variables (for example ``OLLAMA_HOST``); the harness never stores or logs
    them.
    """

    connector = get_connector(settings.provider)
    logger.info("initializing chat model %s via %s connector", settings.model, settings.provider)

    model = connector.create_chat_model(settings.model, temperature=settings.temperature)
    if not isinstance(model, BaseChatModel):
        raise TypeError("configured model is not a chat model")
    return model
