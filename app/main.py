"""FastAPI application: wire dependencies once at startup, then serve.

The lifespan handler loads the FAISS index and compiles the graph a single time and
stores both on `app.state`. If the index is missing, the process still starts — it
just marks itself degraded so `/health` reports it and `/chat` returns 503 with a
pointer to the ingest script. That "start unhealthy rather than crash" behavior is a
deliberate failure-handling choice.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agent.graph import build_graph
from app.api.routes import router
from app.config import get_settings
from app.llm import get_chat_model, get_embeddings
from app.rag.retriever import Retriever
from app.rag.store import load_index


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    _configure_logging(settings.log_level)
    log = logging.getLogger("app.startup")

    app.state.graph = None
    app.state.chunk_count = 0

    try:
        embeddings = get_embeddings(settings)
        store = load_index(embeddings, settings.vectorstore_dir)
        retriever = Retriever(
            store=store,
            k=settings.retrieval_k,
            relevance_threshold=settings.relevance_threshold,
        )
        graph = build_graph(get_chat_model(settings), retriever)

        app.state.graph = graph
        app.state.chunk_count = store.index.ntotal
        log.info("index loaded: %d vectors", app.state.chunk_count)
    except FileNotFoundError as exc:
        # Missing index is an expected, recoverable state — degrade, don't crash.
        log.error("starting in degraded mode: %s", exc)

    yield


app = FastAPI(
    title="Acme Corp Policy RAG Agent",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
