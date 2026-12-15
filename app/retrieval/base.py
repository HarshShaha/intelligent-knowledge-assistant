"""Core retrieval schemas and interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RetrievalFilters:
    """Metadata filters applied during retrieval."""

    collection_id: str | None = None
    document_id: str | None = None
    file_type: str | None = None


@dataclass(slots=True)
class RetrievedChunk:
    """Retrieved document chunk with scoring provenance across retrieval stages."""

    chunk_id: str
    document_id: str
    collection_id: str
    filename: str
    file_type: str
    page_number: int | None
    chunk_index: int
    content: str
    score: float
    rank: int = 1
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None

    def to_dict(self, include_embedding: bool = False) -> dict[str, Any]:
        """Serialize chunk for API responses and persistence (without heavy vectors by default)."""
        data: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "collection_id": self.collection_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "score": round(float(self.score), 6),
            "rank": self.rank,
            "dense_score": round(float(self.dense_score), 6) if self.dense_score is not None else None,
            "bm25_score": round(float(self.bm25_score), 6) if self.bm25_score is not None else None,
            "rrf_score": round(float(self.rrf_score), 6) if self.rrf_score is not None else None,
            "rerank_score": round(float(self.rerank_score), 6) if self.rerank_score is not None else None,
            "metadata": self.metadata,
        }
        if include_embedding and self.embedding is not None:
            data["embedding"] = self.embedding
        return data
