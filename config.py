"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int_from_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Enterprise RAG Assistant")
    app_env: str = os.getenv("APP_ENV", "development")
    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = _int_from_env("APP_PORT", 8000)
    vector_store_path: Path = Path(os.getenv("VECTOR_STORE_PATH", "data/vector_store.sqlite3"))
    memory_store_path: Path = Path(os.getenv("MEMORY_STORE_PATH", "data/memory.sqlite3"))
    embedding_dimensions: int = _int_from_env("EMBEDDING_DIMENSIONS", 256)
    chunk_size: int = _int_from_env("CHUNK_SIZE", 900)
    chunk_overlap: int = _int_from_env("CHUNK_OVERLAP", 150)
    default_top_k: int = _int_from_env("DEFAULT_TOP_K", 5)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("LLM_MODEL", "")


def load_settings() -> Settings:
    return Settings()

