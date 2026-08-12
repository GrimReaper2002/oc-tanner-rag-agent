"""Routing is a pure function — the cheapest, most testable part of the graph."""

from __future__ import annotations

from app.agent.nodes import route


def test_empty_chunks_route_to_refuse():
    assert route({"messages": [], "query": "q", "chunks": []}) == "refuse"


def test_nonempty_chunks_route_to_generate():
    state = {"messages": [], "query": "q", "chunks": [{"section": "1.", "text": "t", "score": 0.9}]}
    assert route(state) == "generate"
