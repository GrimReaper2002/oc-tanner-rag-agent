"""Provider functions the API layer depends on.

These read the compiled graph off `app.state`, where the lifespan handler put it once
at startup. Declaring them as FastAPI dependencies is also the seam the tests use to
inject a graph built on a fake model — see tests/test_api.py.
"""

from __future__ import annotations

from fastapi import Request
from langgraph.graph.state import CompiledStateGraph


def get_graph(request: Request) -> CompiledStateGraph | None:
    """The compiled agent graph, or None if the index failed to load at startup."""
    return getattr(request.app.state, "graph", None)


def get_chunk_count(request: Request) -> int:
    """Number of vectors in the loaded index (0 if not loaded)."""
    return getattr(request.app.state, "chunk_count", 0)
