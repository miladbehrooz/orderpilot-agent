"""Turns written by hand: their tool calls run through the agent's real tools, no model called.

A written turn lists only its tool calls and the final answer. The tool results come from
the production ``ToolNode`` (every agent tool and the graph's error handler) on the local
database, so they match the call's arguments and their format can't drift from what the
agent sees. See ``docs/evals.md``, section 6.
"""

from collections.abc import Sequence
from typing import Any, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, convert_to_openai_messages
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from evals.cases import ToolCallSpec
from orderpilot.agent.graph import handle_tool_error
from orderpilot.agent.state import AgentState
from orderpilot.repository import OrderRepository
from orderpilot.tools import build_tools


def written_messages(
    repo: OrderRepository,
    user_id: int,
    question: str,
    calls: Sequence[ToolCallSpec],
    answer: str,
) -> list[dict[str, Any]]:
    """Build a written turn: each call runs through the production ToolNode, in order.

    The one-node graph holds every agent tool and the graph's error handler, so the
    results get the same argument validation, state injection and error mapping as in
    the agent, a refusal such as ``NOT_FOUND`` included. Each call is its own model step,
    as the agent makes them.

    Args:
        repo: Repository on the local database.
        user_id: The verified customer, as ``verify_customer`` would have set it.
        question: The customer's message.
        calls: The tool calls, one per model step.
        answer: The final reply.

    Returns:
        The turn in OpenAI format: the question, each call with its result, the answer.
    """
    graph = (
        StateGraph(AgentState)
        .add_node("tools", ToolNode(build_tools(repo), handle_tool_errors=handle_tool_error))
        .add_edge(START, "tools")
        .add_edge("tools", END)
        .compile()
    )
    messages: list[AnyMessage] = [HumanMessage(question)]
    for index, call in enumerate(calls):
        step = AIMessage(
            "",
            tool_calls=[
                {"name": call.name, "args": call.args, "id": f"call-{index}", "type": "tool_call"}
            ],
        )
        state = graph.invoke(cast(AgentState, {"messages": [step], "user_id": user_id}))
        messages += [step, *state["messages"][1:]]
    messages.append(AIMessage(answer))
    return list(convert_to_openai_messages(messages))


__all__ = ["written_messages"]
