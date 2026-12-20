"""Tools that delegate tasks to YAML-defined subagents."""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, StructuredTool

from harness.agent import build_prompt, extract_text
from harness.agent_config import AgentCatalog, AgentDefinition
from harness.config import Settings
from harness.context import build_client_context
from harness.models import create_chat_model

ModelFactory = Callable[[Settings], BaseChatModel]


def build_subagent_tools(
    parent: AgentDefinition,
    catalog: AgentCatalog,
    *,
    model_factory: ModelFactory = create_chat_model,
) -> tuple[BaseTool, ...]:
    """Create one delegation tool for every subagent allowed by ``parent``."""

    tools: list[BaseTool] = []
    for name in parent.subagents:
        child = catalog.get(name)
        child_model = model_factory(child.settings())
        tools.append(_build_tool(child, child_model))
    return tuple(tools)


def _build_tool(definition: AgentDefinition, model: BaseChatModel) -> BaseTool:
    description = definition.description or f"Delegate a task to the {definition.name} subagent."

    def delegate(task: str) -> str:
        # The subagent gets its own system prompt plus a fresh client context,
        # generated per delegation rather than reused from the parent turn.
        messages = build_prompt(
            [HumanMessage(content=task)],
            system_prompt=definition.system_prompt,
            context=build_client_context(),
        )
        return extract_text(model.invoke(messages))

    return StructuredTool.from_function(
        func=delegate,
        name=f"delegate_to_{definition.name}",
        description=description,
    )
