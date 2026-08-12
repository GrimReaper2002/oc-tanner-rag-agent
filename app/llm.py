"""The provider seam.

Every OpenAI-specific import lives here. Nodes, retrieval, and ingestion ask this
module for a chat model or an embeddings client and never construct one directly.
To move to Azure OpenAI, Anthropic (plus a separate embeddings provider), or a local
model, you rewrite these two functions and touch nothing else.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import Settings, get_settings


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Return the chat model. temperature=0 for deterministic, extraction-style answers."""
    settings = settings or get_settings()
    return ChatOpenAI(
        model=settings.chat_model,
        temperature=0,
        api_key=settings.openai_api_key,
    )


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Return the embeddings client. Must be the same model at index and query time."""
    settings = settings or get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )
