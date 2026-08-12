"""API contract and failure modes via TestClient with dependency overrides.

The graph dependency is overridden so nothing here needs a key or the network; the
FastAPI lifespan (which would load the real index) is bypassed by not using a
`with` block around the client for these override-based tests.
"""

from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.agent.graph import build_graph
from app.dependencies import get_graph
from app.main import app
from tests.stubs import StubRetriever, hit


def _client_with_graph(graph) -> TestClient:
    app.dependency_overrides[get_graph] = lambda: graph
    return TestClient(app)


def teardown_function() -> None:
    app.dependency_overrides.clear()


def test_happy_path_returns_exact_contract():
    graph = build_graph(
        FakeListChatModel(responses=["Refunds are within 30 days of delivery."]),
        StubRetriever([[hit("1. REFUNDS AND RETURNS")]]),
    )
    client = _client_with_graph(graph)

    resp = client.post("/chat", json={"session_id": "abc-123", "message": "refund window?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"] == "abc-123"
    assert body["response"] == "Refunds are within 30 days of delivery."
    assert body["sources"][0]["section"] == "1. REFUNDS AND RETURNS"


def test_empty_message_is_rejected_422():
    client = _client_with_graph(build_graph(FakeListChatModel(responses=["x"]), StubRetriever([[]])))
    resp = client.post("/chat", json={"session_id": "abc-123", "message": ""})
    assert resp.status_code == 422


class _RaisingGraph:
    """Stands in for a compiled graph whose invocation blows up (e.g. provider down)."""

    async def ainvoke(self, *_args, **_kwargs):
        raise RuntimeError("provider exploded: sk-secret-should-not-leak")


def test_upstream_failure_returns_502_without_leaking():
    client = _client_with_graph(_RaisingGraph())
    resp = client.post("/chat", json={"session_id": "abc-123", "message": "refund window?"})
    assert resp.status_code == 502
    # The safe message is returned; the raw exception text never reaches the client.
    assert "secret" not in resp.text
    assert "retry" in resp.json()["detail"].lower()


def test_missing_index_returns_503():
    client = _client_with_graph(None)  # simulates index that failed to load at startup
    resp = client.post("/chat", json={"session_id": "abc-123", "message": "refund window?"})
    assert resp.status_code == 503
    assert "ingest" in resp.json()["detail"].lower()


def test_health_reports_degraded_without_index():
    client = _client_with_graph(None)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["index_loaded"] is False
