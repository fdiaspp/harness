"""Deterministic fake chat model used by the test suite.

It implements ``BaseChatModel`` directly so tests never touch a provider SDK,
a network socket or an API key. Responses are consumed in order and every call
is recorded, which lets tests assert on the exact prompt the agent built.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class FakeChatModel(BaseChatModel):
    """Chat model that replays canned replies and records its prompts."""

    responses: list[str] = Field(default_factory=lambda: ["fake reply"])
    scripted_messages: list[AnyMessage] = Field(default_factory=list)
    calls: list[list[AnyMessage]] = Field(default_factory=list)
    fail_with: str | None = None

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(
        self,
        messages: list[AnyMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        if self.fail_with is not None:
            raise RuntimeError(self.fail_with)

        index = len(self.calls) - 1
        if index < len(self.scripted_messages):
            return ChatResult(generations=[ChatGeneration(message=self.scripted_messages[index])])
        text = self.responses[index] if index < len(self.responses) else self.responses[-1]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def last_prompt(self) -> Sequence[AnyMessage]:
        """Return the prompt passed to the most recent call."""

        return self.calls[-1]

    def bind_tools(self, tools: Sequence[object], **kwargs: Any) -> BaseChatModel:
        """Accept bound tools without changing behaviour (offline tool tests)."""

        del tools, kwargs
        return self
