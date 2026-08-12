"""Query-time retrieval with a relevance floor.

Wraps a FAISS store behind a tiny interface (`retrieve`) that returns typed hits and
their scores. If nothing clears the threshold, it returns an empty list rather than
the top-k anyway — the empty list is the signal the agent uses to refuse instead of
answering from irrelevant context.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_community.vectorstores import FAISS


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    section: str
    score: float


class Retriever:
    """Thin, testable wrapper over a vector store."""

    def __init__(self, store: FAISS, k: int, relevance_threshold: float) -> None:
        self._store = store
        self._k = k
        self._threshold = relevance_threshold

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Return hits at or above the relevance threshold, best first (may be empty)."""
        results = self._store.similarity_search_with_relevance_scores(query, k=self._k)
        hits = [
            RetrievedChunk(
                text=doc.page_content,
                section=doc.metadata.get("section", "Unknown"),
                score=float(score),
            )
            for doc, score in results
            if score >= self._threshold
        ]
        return hits
