"""Query-time retrieval with a cosine-similarity floor.

Wraps a FAISS store behind a tiny interface (`retrieve`) that returns typed hits and
their cosine-similarity scores. The index is built with inner-product over normalized
embeddings, so `similarity_search_with_score` yields cosine similarity directly
(higher is better). If nothing clears the threshold, it returns an empty list rather
than the top-k anyway — the empty list is the signal the agent uses to refuse instead
of answering from irrelevant context.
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
        """Return hits at or above the cosine threshold, best first (may be empty)."""
        results = self._store.similarity_search_with_score(query, k=self._k)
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
