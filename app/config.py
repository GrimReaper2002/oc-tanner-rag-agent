"""Typed application settings loaded from the environment / .env.

Centralizing configuration here means model IDs, the retrieval knobs, and the
vector-store location live in exactly one place. A reviewer swapping providers or
tuning retrieval touches this file and nothing else.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration, typed and defaulted."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider credentials. No default: absence is a real, reportable error.
    openai_api_key: str = ""

    # Model selection — the provider seam. See app/llm.py.
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Vector store location (relative paths resolve against the process CWD).
    vectorstore_dir: Path = Path("vectorstore")

    # Retrieval knobs.
    retrieval_k: int = 4
    relevance_threshold: float = 0.3

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return a process-wide singleton so the .env is read once."""
    return Settings()
