"""The agent's working state — deliberately minimal.

Three fields: the running conversation, the contextualized query for this turn, and
the chunks retrieved for this turn. `query` and `chunks` are per-turn scratch and are
reset at the start of every turn so context can never leak across turns. `messages`
is the only thing that persists, and the checkpointer owns it.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # session history
    query: str  # contextualized, standalone search query
    chunks: list[dict]  # retrieved hits for this turn: {text, section, score}
