"""FastAPI dependency injection providers."""

from __future__ import annotations

from fastapi import Depends
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.embeddings.base import BaseEmbedder
from app.embeddings.sentence_transformer import get_embedder
from app.llm.base import BaseLLMClient
from app.retrieval.engine import RetrievalEngine


def get_embedding_engine() -> BaseEmbedder:
    """Provide configured embedding engine."""
    return get_embedder()


def get_retrieval_engine(
    db: Session = Depends(get_db),
    embedder: BaseEmbedder = Depends(get_embedding_engine),
) -> RetrievalEngine:
    """Provide configured RetrievalEngine."""
    return RetrievalEngine(db, embedder=embedder)


def get_optional_llm_client() -> BaseLLMClient | None:
    """Override hook for tests; production instantiates OpenAICompatibleLLMClient lazily."""
    return None
