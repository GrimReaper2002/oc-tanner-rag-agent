"""Tiny retrieval-grounded eval harness.

Runs a handful of question / expected-fact pairs through the compiled graph against
the real index and prints pass/fail. "Pass" = every expected substring appears in the
answer (case-insensitive). This is a smoke test of answer quality, not a benchmark —
it needs the index built and an OPENAI_API_KEY set.

    python -m scripts.eval
"""

from __future__ import annotations

import sys

from langchain_core.messages import HumanMessage

from app.agent.graph import build_graph
from app.config import get_settings
from app.llm import get_chat_model, get_embeddings
from app.rag.retriever import Retriever
from app.rag.store import load_index

# (question, [substrings that must all appear], should_refuse)
# Assertions target stable facts (numbers, entities), not exact phrasing: even at
# temperature 0 the model paraphrases, so matching on wording would be flaky.
CASES: list[tuple[str, list[str], bool]] = [
    ("What is the refund window, and is there a restocking fee?", ["30 days", "delivery", "500"], False),
    ("Do you ship to Germany?", ["Canada"], False),
    ("Can I get a refund on a gift card I bought 10 days ago?", ["gift card"], False),
    ("How much does the Extended Protection Plan cost?", ["varies"], False),
    ("When do loyalty points expire?", ["12 months"], False),
    ("Do you offer student discounts?", [], True),
]

REFUSAL_MARKER = "couldn't find"


def main() -> None:
    settings = get_settings()
    if not settings.openai_api_key:
        print("OPENAI_API_KEY not set.", file=sys.stderr)
        raise SystemExit(1)

    embeddings = get_embeddings(settings)
    store = load_index(embeddings, settings.vectorstore_dir)
    retriever = Retriever(store, settings.retrieval_k, settings.relevance_threshold)
    graph = build_graph(get_chat_model(settings), retriever)

    passed = 0
    for i, (question, expected, should_refuse) in enumerate(CASES):
        result = graph.invoke(
            {"messages": [HumanMessage(question)]},
            config={"configurable": {"thread_id": f"eval-{i}"}},
        )
        answer = result["messages"][-1].content
        low = answer.lower()

        if should_refuse:
            ok = REFUSAL_MARKER in low
        else:
            ok = REFUSAL_MARKER not in low and all(s.lower() in low for s in expected)

        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {question}")
        if not ok:
            print(f"        expected {'refusal' if should_refuse else expected}")
            print(f"        got: {answer[:200]}")

    print(f"\n{passed}/{len(CASES)} passed")
    raise SystemExit(0 if passed == len(CASES) else 1)


if __name__ == "__main__":
    main()
