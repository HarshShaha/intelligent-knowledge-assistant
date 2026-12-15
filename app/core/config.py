"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central environment-driven configuration for Intelligent Knowledge Assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application metadata
    app_name: str = "Intelligent Knowledge Assistant"
    app_version: str = "0.1.0"
    app_env: str = "development"
    log_level: str = "INFO"
    developer_name: str = "Harsh Shaha"
    developer_contact: str = "https://github.com/HarshShaha"

    # Database
    postgres_user: str = "ika_user"
    postgres_password: str = "change_me_strong_password"
    postgres_db: str = "ika_db"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    database_url: str = "sqlite:///./data/ika_local.db"

    # Storage & uploads
    upload_dir: Path = Path("./data/uploads")
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = Field(default=384, ge=64, le=4096)
    embedding_batch_size: int = Field(default=32, ge=1, le=512)

    # Chunking defaults
    default_chunk_strategy: Literal["fixed", "recursive", "sentence"] = "recursive"
    default_chunk_size: int = Field(default=800, ge=100, le=8000)
    default_chunk_overlap: int = Field(default=120, ge=0, le=2000)

    # Retrieval defaults
    default_retrieval_strategy: Literal[
        "dense", "bm25", "hybrid", "hybrid_rrf", "mmr", "hybrid_rerank"
    ] = "hybrid_rrf"
    default_top_k: int = Field(default=5, ge=1, le=50)
    default_candidates_k: int = Field(default=20, ge=1, le=200)
    default_similarity_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    default_rerank_top_n: int = Field(default=5, ge=1, le=50)

    # LLM Provider
    llm_provider: Literal["openai", "ollama", "openai_compatible"] = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: SecretStr | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_context_window_tokens: int = Field(default=6000, ge=500, le=128000)

    # Local Ollama fallback configuration
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1"

    # Server URLs
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    backend_url: str = "http://localhost:8000"

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_postgres(self) -> bool:
        """Return True when configured database is PostgreSQL."""
        return self.database_url.startswith("postgresql")

    @property
    def has_api_key(self) -> bool:
        """Return True if a non-empty LLM API key is configured."""
        return bool(self.llm_api_key and self.llm_api_key.get_secret_value().strip())

    def safe_summary(self) -> dict[str, object]:
        """Return non-sensitive settings safe for API/UI display."""
        return {
            "app_name": self.app_name,
            "app_version": self.app_version,
            "app_env": self.app_env,
            "developer_name": self.developer_name,
            "developer_contact": self.developer_contact,
            "database_backend": "postgresql+pgvector" if self.is_postgres else "sqlite+local",
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedding_dimension,
            "default_chunk_strategy": self.default_chunk_strategy,
            "default_chunk_size": self.default_chunk_size,
            "default_chunk_overlap": self.default_chunk_overlap,
            "default_retrieval_strategy": self.default_retrieval_strategy,
            "default_top_k": self.default_top_k,
            "default_candidates_k": self.default_candidates_k,
            "default_similarity_threshold": self.default_similarity_threshold,
            "reranker_model": self.reranker_model,
            "default_rerank_top_n": self.default_rerank_top_n,
            "llm_provider": self.llm_provider,
            "llm_model": self.ollama_model if self.llm_provider == "ollama" else self.llm_model,
            "llm_base_url": self.ollama_base_url if self.llm_provider == "ollama" else self.llm_base_url,
            "llm_temperature": self.llm_temperature,
            "llm_max_tokens": self.llm_max_tokens,
            "llm_context_window_tokens": self.llm_context_window_tokens,
            "llm_api_key_configured": self.has_api_key,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings
