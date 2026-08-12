"""Assemble the four-node StateGraph.

    START -> contextualize -> retrieve -> (route) -> generate -> END
                                                  \\-> refuse   -> END

The graph is compiled with a MemorySaver checkpointer; `thread_id=session_id` (set by
the caller) is the only session plumbing in the codebase. No prebuilt agent helper is
used; the control flow is spelled out explicitly below.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.nodes import Nodes, route
from app.agent.state import AgentState
from app.rag.retriever import Retriever


def build_graph(llm: BaseChatModel, retriever: Retriever) -> CompiledStateGraph:
    """Wire and compile the agent graph with injected model and retriever."""
    nodes = Nodes(llm=llm, retriever=retriever)

    builder = StateGraph(AgentState)
    builder.add_node("contextualize", nodes.contextualize)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("generate", nodes.generate)
    builder.add_node("refuse", nodes.refuse)

    builder.add_edge(START, "contextualize")
    builder.add_edge("contextualize", "retrieve")
    builder.add_conditional_edges(
        "retrieve", route, {"generate": "generate", "refuse": "refuse"}
    )
    builder.add_edge("generate", END)
    builder.add_edge("refuse", END)

    return builder.compile(checkpointer=MemorySaver())
