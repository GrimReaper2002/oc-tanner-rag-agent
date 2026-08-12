"""HTTP surface: POST /chat and GET /health.

The route layer knows nothing about LangGraph internals beyond invoking a compiled
graph and reading the two per-turn fields it needs off the result. All failure modes
are translated into deliberate HTTP codes here — a missing index is a 503, an upstream
provider error is a 502 — so the client never sees a stack trace.
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, status
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph

from app.dependencies import get_chunk_count, get_graph
from app.schemas import ChatRequest, ChatResponse, Source

logger = logging.getLogger("app.chat")

router = APIRouter()


@router.get("/health")
def health(
    graph: CompiledStateGraph | None = Depends(get_graph),
    chunk_count: int = Depends(get_chunk_count),
) -> dict:
    """Liveness plus index status — the first thing to hit when something looks wrong."""
    index_loaded = graph is not None
    return {
        "status": "ok" if index_loaded else "degraded",
        "index_loaded": index_loaded,
        "chunk_count": chunk_count,
    }


@router.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    graph: CompiledStateGraph | None = Depends(get_graph),
) -> ChatResponse:
    """Run one conversational turn through the agent graph."""
    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Vector index is not loaded. Run the ingest script: "
                "python -m scripts.ingest --source data/acme_corp_customer_policies.txt"
            ),
        )

    started = time.perf_counter()
    try:
        result = await graph.ainvoke(
            {"messages": [HumanMessage(req.message)]},
            config={"configurable": {"thread_id": req.session_id}},
        )
    except Exception:
        # Log the real cause server-side; never leak provider errors to the client.
        logger.exception("graph invocation failed for session=%s", req.session_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream model or embedding service failed. Please retry.",
        )

    answer = result["messages"][-1].content
    chunks = result.get("chunks", [])
    sources = [Source(section=c["section"], score=c["score"]) for c in chunks]

    latency_ms = round((time.perf_counter() - started) * 1000)
    logger.info(
        "chat session=%s latency_ms=%d chunks=%d refused=%s",
        req.session_id,
        latency_ms,
        len(chunks),
        not chunks,
    )

    return ChatResponse(session_id=req.session_id, response=answer, sources=sources)
