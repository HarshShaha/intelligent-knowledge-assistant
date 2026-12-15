"""Cross-encoder reranking module."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

from app.core.config import get_settings
from app.core.exceptions import RetrievalError
from app.core.logging import get_logger
from app.retrieval.base import RetrievedChunk

logger = get_logger(__name__)


class CrossEncoderReranker:
    """Reorders retrieved candidate chunks using a cross-encoder relevance model."""

    def __init__(
        self,
        model_name: str | None = None,
        scorer: Callable[[list[tuple[str, str]]], list[float]] | None = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.reranker_model
        self._custom_scorer = scorer
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                logger.info("Loading cross-encoder reranker '%s'...", self.model_name)
                self._model = CrossEncoder(self.model_name)
            except Exception as exc:
                raise RetrievalError(
                    f"Failed to load cross-encoder '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_n: int = 5,
    ) -> list[RetrievedChunk]:
        """Score (query, passage) pairs and return top_n reordered chunks."""
        if not candidates:
            return []
        if not query.strip():
            return candidates[:top_n]

        pairs = [(query, c.content) for c in candidates]
        try:
            if self._custom_scorer is not None:
                raw_scores = self._custom_scorer(pairs)
            else:
                model = self._load_model()
                raw_scores = [float(s) for s in model.predict(pairs)]
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalError(f"Cross-encoder reranking failed: {exc}") from exc

        for chunk, r_score in zip(candidates, raw_scores, strict=True):
            chunk.rerank_score = float(r_score)
            chunk.score = float(r_score)

        reranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)[:top_n]
        for idx, item in enumerate(reranked, start=1):
            item.rank = idx
        return reranked


@lru_cache(maxsize=2)
def get_reranker(model_name: str | None = None) -> CrossEncoderReranker:
    """Return cached CrossEncoderReranker instance."""
    return CrossEncoderReranker(model_name=model_name)
