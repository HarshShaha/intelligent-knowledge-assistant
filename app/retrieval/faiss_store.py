"""Experimental FAISS vector store for benchmarking against PostgreSQL pgvector."""

from __future__ import annotations

import time
from typing import Any

import faiss
import numpy as np

from app.retrieval.base import RetrievalFilters, RetrievedChunk


class FaissExperimentalStore:
    """In-memory normalized IndexFlatIP store synchronized from indexed chunks."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self._chunks: list[RetrievedChunk] = []

    @property
    def size(self) -> int:
        """Number of vectors currently indexed in FAISS."""
        return len(self._chunks)

    def build_from_chunks(self, chunks: list[dict[str, Any]]) -> float:
        """Rebuild FAISS index from chunk dicts; returns build latency in ms."""
        start = time.perf_counter()
        self.index.reset()
        self._chunks.clear()

        if not chunks:
            return (time.perf_counter() - start) * 1000.0

        vectors = np.asarray([c["embedding"] for c in chunks], dtype=np.float32)
        faiss.normalize_L2(vectors)
        self.index.add(vectors)

        for item in chunks:
            self._chunks.append(
                RetrievedChunk(
                    chunk_id=item["chunk_id"],
                    document_id=item["document_id"],
                    collection_id=item["collection_id"],
                    filename=item["filename"],
                    file_type=item["file_type"],
                    page_number=item.get("page_number"),
                    chunk_index=item["chunk_index"],
                    content=item["content"],
                    score=0.0,
                    metadata=dict(item.get("metadata") or {}),
                    embedding=list(item["embedding"]),
                )
            )
        return (time.perf_counter() - start) * 1000.0

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        """Query FAISS index and apply optional metadata filters."""
        if self.size == 0:
            return []

        q = np.asarray([query_embedding], dtype=np.float32)
        faiss.normalize_L2(q)

        # Over-fetch when filtering so top_k filtered matches remain available
        fetch_k = min(self.size, max(top_k * 4, top_k)) if filters else min(self.size, top_k)
        scores, indices = self.index.search(q, fetch_k)

        results: list[RetrievedChunk] = []
        for idx, sim in zip(indices[0], scores[0], strict=True):
            if idx < 0 or idx >= self.size:
                continue
            base = self._chunks[idx]
            if filters:
                if filters.collection_id and base.collection_id != filters.collection_id:
                    continue
                if filters.document_id and base.document_id != filters.document_id:
                    continue
                if filters.file_type and base.file_type != filters.file_type.lower():
                    continue
            results.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    document_id=base.document_id,
                    collection_id=base.collection_id,
                    filename=base.filename,
                    file_type=base.file_type,
                    page_number=base.page_number,
                    chunk_index=base.chunk_index,
                    content=base.content,
                    score=float(sim),
                    dense_score=float(sim),
                    rank=len(results) + 1,
                    metadata=dict(base.metadata),
                    embedding=base.embedding,
                )
            )
            if len(results) >= top_k:
                break
        return results
