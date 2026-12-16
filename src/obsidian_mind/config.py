"""Application configuration and settings management."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="OBSIDIAN_MIND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    vault_path: Path = Field(
        default=Path("./sample_vault"),
        description="Path to the Obsidian vault root directory.",
    )
    persist_dir: Path = Field(
        default=Path("./.obsidian_mind_db"),
        description="Directory for ChromaDB vector index and incremental manifest.",
    )
    collection_name: str = Field(
        default="obsidian_vault",
        description="ChromaDB collection name.",
    )

    # Provider settings: "local" works 100% offline with zero API keys
    llm_provider: Literal["local", "openai", "ollama", "gemini"] = Field(
        default="local",
        description="LLM backend provider.",
    )
    embedding_provider: Literal["local", "openai", "ollama", "gemini"] = Field(
        default="local",
        description="Embedding backend provider.",
    )

    llm_model: str = Field(
        default="gpt-4o-mini",
        description="Model name for the selected LLM provider.",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Model name for the selected embedding provider.",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL when using Ollama.",
    )

    # Chunking & retrieval parameters
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    graph_hops: int = Field(default=1, ge=0, le=3)
    hybrid_alpha: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Weight for dense vector retrieval vs BM25 lexical retrieval in RRF.",
    )
    ignore_dirs: tuple[str, ...] = (".obsidian", ".trash", ".git", ".obsidian_mind_db")


def get_settings(**overrides: object) -> Settings:
    """Create a Settings instance with optional runtime overrides."""
    return Settings(**overrides)
