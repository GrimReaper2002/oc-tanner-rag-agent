"""One-time ingestion CLI: build the FAISS index from a policy document.

    python -m scripts.ingest --source data/acme_corp_customer_policies.txt [--rebuild]

Ingestion is a script, not an HTTP endpoint, on purpose: it is a bootstrap step run
once by whoever operates the service. A script has no auth surface, no multipart
upload handling, and no async-indexing concern. An endpoint would need all three.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.llm import get_embeddings
from app.rag.chunking import chunk_document, count_sections
from app.rag.store import build_index, index_exists


def _fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the FAISS index from a document.")
    parser.add_argument("--source", required=True, help="Path to the source .txt document")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Overwrite an existing index instead of refusing.",
    )
    args = parser.parse_args()

    settings = get_settings()
    source = Path(args.source)

    if not source.exists():
        _fail(f"source file not found: {source}")
    text = source.read_text(encoding="utf-8").strip()
    if not text:
        _fail(f"source file is empty: {source}")

    if index_exists(settings.vectorstore_dir) and not args.rebuild:
        _fail(
            f"an index already exists at '{settings.vectorstore_dir}'. "
            "Re-run with --rebuild to overwrite it."
        )

    if not settings.openai_api_key:
        _fail("OPENAI_API_KEY is not set. Add it to your .env before ingesting.")

    chunks = chunk_document(text, source=source.name)
    if not chunks:
        _fail("no chunks produced from the source document.")

    build_index(chunks, get_embeddings(settings), settings.vectorstore_dir)

    print("Ingestion complete.")
    print(f"  source      : {source}")
    print(f"  characters  : {len(text):,}")
    print(f"  sections    : {count_sections(text)}")
    print(f"  chunks      : {len(chunks)}")
    print(f"  output      : {settings.vectorstore_dir}")


if __name__ == "__main__":
    main()
