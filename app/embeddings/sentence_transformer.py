"""SentenceTransformers embedding provider with batching and dimension checks."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.core.config import get_settings
from app.core.exceptions import EmbeddingError
from app.core.logging import get_logger
from app.embeddings.base import BaseEmbedder

logger = get_logger(__name__)


class SentenceTransformerEmbedder(BaseEmbedder):
    """Configurable Hugging Face / SentenceTransformers embedding engine."""

    def __init__(
        self,
        model_name: str | None = None,
        expected_dimension: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.expected_dimension = expected_dimension or settings.embedding_dimension
        self.batch_size = batch_size or settings.embedding_batch_size
        self._model: Any = None
        self.dimension = self.expected_dimension

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model '%s'...", self.model_name)
                self._model = SentenceTransformer(self.model_name)
                actual_dim = self._model.get_sentence_embedding_dimension()
                if actual_dim is not None:
                    if self.expected_dimension and actual_dim != self.expected_dimension:
                        raise EmbeddingError(
                            f"Embedding dimension mismatch for '{self.model_name}': "
                            f"model produces {actual_dim}, database expects {self.expected_dimension}."
                        )
                    self.dimension = int(actual_dim)
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        try:
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [[float(v) for v in row] for row in vectors]
        except Exception as exc:
            raise EmbeddingError(f"Document embedding generation failed: {exc}") from exc

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise EmbeddingError("Query text for embedding cannot be empty.")
        model = self._load_model()
        try:
            vec = model.encode(
                query,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [float(v) for v in vec]
        except Exception as exc:
            raise EmbeddingError(f"Query embedding generation failed: {exc}") from exc


@lru_cache(maxsize=4)
def get_embedder(model_name: str | None = None, expected_dimension: int | None = None) -> BaseEmbedder:
    """Return cached embedder instance for the requested model."""
    settings = get_settings()
    return SentenceTransformerEmbedder(
        model_name=model_name or settings.embedding_model,
        expected_dimension=expected_dimension or settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
    )
