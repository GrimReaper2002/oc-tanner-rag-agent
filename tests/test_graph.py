"""Graph behavior with a fake model and stub retriever — no network, no key."""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage

from app.agent.graph import build_graph
from app.agent.prompts import REFUSAL_TEXT
from tests.stubs import StubRetriever, hit


def _invoke(graph, message: str, session: str) -> dict:
    return graph.invoke(
        {"messages": [HumanMessage(message)]},
        config={"configurable": {"thread_id": session}},
    )


def test_empty_retrieval_refuses_without_calling_model():
    # Empty responses => the fake raises if invoked. Reaching the refusal proves the
    # refuse path never touches the model.
    graph = build_graph(FakeListChatModel(responses=[]), StubRetriever([[]]))
    result = _invoke(graph, "Do you offer student discounts?", "s1")
    assert result["messages"][-1].content == REFUSAL_TEXT


def test_populated_retrieval_generates_answer():
    graph = build_graph(
        FakeListChatModel(responses=["Grounded answer from context."]),
        StubRetriever([[hit("1. REFUNDS AND RETURNS")]]),
    )
    result = _invoke(graph, "What is the refund window?", "s2")
    assert result["messages"][-1].content == "Grounded answer from context."
    assert result["chunks"][0]["section"] == "1. REFUNDS AND RETURNS"


def test_two_turns_accumulate_history_and_replace_chunks():
    # Turn 1 uses no history (contextualize is skipped) -> 1 model call (generate).
    # Turn 2 has history -> contextualize + generate -> 2 model calls.
    graph = build_graph(
        FakeListChatModel(responses=["answer-1", "clothing standalone query", "answer-2"]),
        StubRetriever([[hit("1. REFUNDS AND RETURNS")], [hit("1. REFUNDS AND RETURNS (clothing)")]]),
    )

    r1 = _invoke(graph, "Refund policy for electronics?", "s3")
    assert r1["chunks"][0]["section"] == "1. REFUNDS AND RETURNS"
    assert len(r1["messages"]) == 2  # human + ai

    r2 = _invoke(graph, "What about clothing?", "s3")
    assert len(r2["messages"]) == 4  # history accumulated across the two turns
    # Turn 2's chunks replaced turn 1's rather than piling up.
    assert len(r2["chunks"]) == 1
    assert r2["chunks"][0]["section"] == "1. REFUNDS AND RETURNS (clothing)"
