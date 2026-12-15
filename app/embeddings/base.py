"""Abstract embedding interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """Interface for text embedding models."""

    model_name: str
    dimension: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate dense vector embeddings for a batch of document passages."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Generate a dense vector embedding for a single query."""
