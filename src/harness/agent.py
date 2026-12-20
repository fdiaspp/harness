"""The single generic orchestrator agent and its LangGraph state graph.

Design notes:

* one node (``orchestrator``) keeps the graph honest: there is exactly one
  place where the model is called, which makes the control flow trivial to
  reason about and to test;
* conversation memory lives in the graph, not in the CLI, through an in-memory
  checkpointer keyed by ``thread_id``;
* the model is injected, so tests run against a fake model without network
  access or API keys.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

logger = logging.getLogger(__name__)


def build_prompt(
    messages: Sequence[AnyMessage],
    *,
    system_prompt: str = "",
    history_limit: int = 0,
) -> list[AnyMessage]:
    """Return the message list sent to the model for a single turn.

    ``history_limit`` caps the number of history messages (0 means unlimited).
    When the window is applied it is advanced to the next human message so the
    model never receives a truncated conversation that starts mid-exchange.
    """

    selected = list(messages)
    if history_limit and len(selected) > history_limit:
        selected = selected[-history_limit:]
        for index, message in enumerate(selected):
            if isinstance(message, HumanMessage):
                selected = selected[index:]
                break

    if system_prompt:
        return [SystemMessage(content=system_prompt), *selected]
    return selected


def extract_text(message: AnyMessage) -> str:
    """Return the plain text of a model message, ignoring non-text blocks."""

    content: Any = message.content
    if isinstance(content, str):
        return content.strip()

    parts: list[str] = []
    if isinstance(content, Sequence):
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
    return "".join(parts).strip()


class Orchestrator:
    """Conversational front end around the compiled orchestrator graph."""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        system_prompt: str = "",
        history_limit: int = 0,
        recursion_limit: int = 25,
        agent_name: str = "orchestrator",
        subagents: Sequence[str] = (),
        tools: Sequence[BaseTool] = (),
    ) -> None:
        self._system_prompt = system_prompt
        self._history_limit = history_limit
        self._recursion_limit = recursion_limit
        self._agent_name = agent_name
        self._subagents = tuple(subagents)
        self._tools = tuple(tools)
        self._thread_id = self._new_thread_id()
        self._graph = self._build_graph(model)

    @property
    def thread_id(self) -> str:
        return self._thread_id

    @property
    def agent_name(self) -> str:
        return self._agent_name

    @property
    def subagents(self) -> tuple[str, ...]:
        return self._subagents

    @property
    def tools(self) -> tuple[BaseTool, ...]:
        return self._tools

    def send(self, text: str) -> str:
        """Send one user turn and return the assistant reply as plain text."""

        result = self._graph.invoke(
            {"messages": [HumanMessage(content=text)]},
            config=self._config(),
        )
        reply: AnyMessage = result["messages"][-1]
        logger.debug(
            "turn completed: %d messages in state, reply type=%s",
            len(result["messages"]),
            type(reply).__name__,
        )
        return extract_text(reply)

    def reset(self) -> None:
        """Start a new conversation thread, discarding in-memory history."""

        self._thread_id = self._new_thread_id()
        logger.info("conversation reset (thread_id=%s)", self._thread_id)

    def _config(self) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": self._thread_id},
            "recursion_limit": self._recursion_limit,
        }

    def _build_graph(self, model: BaseChatModel) -> Any:
        system_prompt = self._system_prompt
        history_limit = self._history_limit

        if self._tools:
            try:
                bound_model = model.bind_tools(self._tools)
            except NotImplementedError:
                # Lightweight/offline models may already emit tool calls but not
                # implement provider-specific schema binding.
                bound_model = model
        else:
            bound_model = model

        def orchestrator(state: MessagesState) -> dict[str, list[AnyMessage]]:
            messages = build_prompt(
                state["messages"],
                system_prompt=system_prompt,
                history_limit=history_limit,
            )
            logger.debug("calling model with %d message(s)", len(messages))
            response = bound_model.invoke(messages)
            if not isinstance(response, AIMessage):
                response = AIMessage(content=extract_text(response))
            return {"messages": [response]}

        graph = StateGraph(MessagesState)
        graph.add_node("orchestrator", orchestrator)
        if self._tools:
            graph.add_node("tools", ToolNode(list(self._tools)))
            graph.add_conditional_edges(
                "orchestrator",
                tools_condition,
                {"tools": "tools", END: END},
            )
            graph.add_edge("tools", "orchestrator")
        else:
            graph.add_edge("orchestrator", END)
        graph.add_edge(START, "orchestrator")
        return graph.compile(checkpointer=InMemorySaver())

    @staticmethod
    def _new_thread_id() -> str:
        return f"session-{uuid4().hex}"
