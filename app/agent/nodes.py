"""Graph node functions, one responsibility each.

Nodes are built by a factory that closes over the chat model and retriever. That
dependency injection is what lets the tests drive the graph with a fake model and a
stub retriever — no network, no API key.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

from app.agent.prompts import (
    CONTEXTUALIZE_PROMPT,
    GENERATE_USER_TEMPLATE,
    GROUNDED_SYSTEM_PROMPT,
    REFUSAL_TEXT,
)
from app.agent.state import AgentState
from app.rag.retriever import Retriever

# How many prior messages to feed the contextualize prompt (bounded to stay cheap).
_HISTORY_WINDOW = 6


def _render_history(messages: list[AnyMessage]) -> str:
    lines = []
    for msg in messages:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def _format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['section']}]\n{c['text']}" for c in chunks)


@dataclass
class Nodes:
    """The four node functions, bound to a chat model and retriever."""

    llm: BaseChatModel
    retriever: Retriever

    def contextualize(self, state: AgentState) -> dict:
        """Rewrite the latest message into a standalone query using recent history.

        First turn (no prior history) skips the LLM call entirely and passes the
        message through. Also resets `chunks` so last turn's context cannot leak.
        """
        messages = state["messages"]
        latest = messages[-1].content
        history = messages[:-1]

        if not history:
            return {"query": latest, "chunks": []}

        prompt = CONTEXTUALIZE_PROMPT.format(
            history=_render_history(history[-_HISTORY_WINDOW:]),
            question=latest,
        )
        rewritten = self.llm.invoke(prompt).content.strip()
        return {"query": rewritten or latest, "chunks": []}

    def retrieve(self, state: AgentState) -> dict:
        """Fetch relevant chunks for the contextualized query."""
        hits = self.retriever.retrieve(state["query"])
        chunks = [{"text": h.text, "section": h.section, "score": h.score} for h in hits]
        return {"chunks": chunks}

    def generate(self, state: AgentState) -> dict:
        """Answer strictly from retrieved chunks."""
        context = _format_context(state["chunks"])
        user = GENERATE_USER_TEMPLATE.format(context=context, question=state["query"])
        answer = self.llm.invoke(
            [SystemMessage(GROUNDED_SYSTEM_PROMPT), HumanMessage(user)]
        )
        return {"messages": [answer]}

    def refuse(self, _state: AgentState) -> dict:
        """Return the fixed refusal. No API call on this path."""
        return {"messages": [AIMessage(REFUSAL_TEXT)]}


def route(state: AgentState) -> str:
    """Conditional edge: refuse when retrieval came back empty, else generate.

    A plain function, not a node and not an LLM call — deterministic and unit-testable.
    """
    return "generate" if state["chunks"] else "refuse"
