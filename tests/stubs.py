"""Test doubles so the suite runs with no network and no API key.

`StubRetriever` returns preset hits; a `FakeListChatModel` (from langchain_core)
stands in for the chat model. An empty-responses fake raises if invoked, which lets a
test *prove* the refuse path never touches the model.
"""

from __future__ import annotations

from app.rag.retriever import RetrievedChunk


class StubRetriever:
    """Returns a queued list of hits per call; the last entry repeats.

    A per-call queue lets a test show that turn 2's chunks replace turn 1's.
    """

    def __init__(self, results: list[list[RetrievedChunk]]) -> None:
        self._results = results
        self._call = 0

    def retrieve(self, query: str) -> list[RetrievedChunk]:  # noqa: ARG002
        idx = min(self._call, len(self._results) - 1)
        self._call += 1
        return self._results[idx]


def hit(section: str, score: float = 0.9, text: str | None = None) -> RetrievedChunk:
    return RetrievedChunk(text=text or f"content of {section}", section=section, score=score)
