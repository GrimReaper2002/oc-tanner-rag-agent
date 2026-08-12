"""FAISS index persistence — the one place that knows how the index is stored.

Swapping FAISS for pgvector or Chroma means rewriting `build_index` / `load_index`
here; nothing upstream imports FAISS directly.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from app.rag.chunking import Chunk


def build_index(chunks: list[Chunk], embeddings: Embeddings, directory: Path) -> FAISS:
    """Embed chunks and persist a FAISS index to `directory`."""
    texts = [c.text for c in chunks]
    metadatas = [c.to_metadata() for c in chunks]

    store = FAISS.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas)
    directory.mkdir(parents=True, exist_ok=True)
    store.save_local(str(directory))
    return store


def load_index(embeddings: Embeddings, directory: Path) -> FAISS:
    """Load a persisted FAISS index. Raises FileNotFoundError if absent.

    `allow_dangerous_deserialization=True` is required because FAISS restores a
    pickled docstore. It is safe here: we only ever load an index this app wrote
    to a local, gitignored directory — never an untrusted file.
    """
    if not index_exists(directory):
        raise FileNotFoundError(
            f"No FAISS index found at '{directory}'. Run the ingest script first: "
            "python -m scripts.ingest --source data/acme_corp_customer_policies.txt"
        )
    return FAISS.load_local(
        str(directory),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def index_exists(directory: Path) -> bool:
    """True if a persisted index is present at `directory`."""
    return (directory / "index.faiss").exists() and (directory / "index.pkl").exists()
