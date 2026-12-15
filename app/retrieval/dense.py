"""Dense vector similarity retrieval via pgvector or NumPy cosine fallback."""

from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk
from app.embeddings.base import BaseEmbedder
from app.retrieval.base import RetrievalFilters, RetrievedChunk


def _cosine_similarities(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0:
        return np.zeros(matrix.shape[0], dtype=np.float32)
    m_norms = np.linalg.norm(matrix, axis=1)
    denom = np.where(m_norms == 0, 1.0, m_norms) * q_norm
    return (matrix @ query_vec) / denom


class DenseRetriever:
    """Retrieves top-K chunks by dense vector cosine similarity."""

    def __init__(self, db: Session, embedder: BaseEmbedder) -> None:
        self.db = db
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        filters: RetrievalFilters | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense vector similarity search with metadata filters."""
        q_vec = query_embedding if query_embedding is not None else self.embedder.embed_query(query)
        dialect_name = self.db.bind.dialect.name if self.db.bind is not None else "sqlite"

        if dialect_name == "postgresql":
            return self._retrieve_pgvector(q_vec, top_k=top_k, similarity_threshold=similarity_threshold, filters=filters)
        return self._retrieve_numpy(q_vec, top_k=top_k, similarity_threshold=similarity_threshold, filters=filters)

    def _base_stmt(self, filters: RetrievalFilters | None):
        stmt = select(DocumentChunk, Document.filename, Document.file_type).join(
            Document, DocumentChunk.document_id == Document.id
        ).where(Document.status == "indexed")
        if filters:
            if filters.collection_id:
                stmt = stmt.where(DocumentChunk.collection_id == filters.collection_id)
            if filters.document_id:
                stmt = stmt.where(DocumentChunk.document_id == filters.document_id)
            if filters.file_type:
                stmt = stmt.where(Document.file_type == filters.file_type.lower())
        return stmt

    def _retrieve_pgvector(
        self,
        q_vec: list[float],
        *,
        top_k: int,
        similarity_threshold: float,
        filters: RetrievalFilters | None,
    ) -> list[RetrievedChunk]:
        distance_expr = DocumentChunk.embedding.cosine_distance(q_vec)
        stmt = self._base_stmt(filters).add_columns(distance_expr.label("distance")).order_by(distance_expr).limit(top_k)
        rows = self.db.execute(stmt).all()
        results: list[RetrievedChunk] = []
        for rank_idx, (chunk, filename, file_type, distance) in enumerate(rows, start=1):
            similarity = max(0.0, 1.0 - float(distance))
            if similarity < similarity_threshold:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    collection_id=chunk.collection_id,
                    filename=filename,
                    file_type=file_type,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=similarity,
                    dense_score=similarity,
                    rank=rank_idx,
                    metadata=dict(chunk.metadata_json or {}),
                    embedding=list(chunk.embedding) if chunk.embedding is not None else None,
                )
            )
        for idx, item in enumerate(results, start=1):
            item.rank = idx
        return results

    def _retrieve_numpy(
        self,
        q_vec: list[float],
        *,
        top_k: int,
        similarity_threshold: float,
        filters: RetrievalFilters | None,
    ) -> list[RetrievedChunk]:
        rows = self.db.execute(self._base_stmt(filters)).all()
        if not rows:
            return []

        q_arr = np.asarray(q_vec, dtype=np.float32)
        matrix = np.asarray([row[0].embedding for row in rows], dtype=np.float32)
        sims = _cosine_similarities(q_arr, matrix)

        scored = []
        for idx, sim in enumerate(sims):
            sim_val = float(sim)
            if sim_val >= similarity_threshold:
                scored.append((idx, sim_val))

        scored.sort(key=lambda item: item[1], reverse=True)
        top_items = scored[:top_k]

        results: list[RetrievedChunk] = []
        for rank_idx, (row_idx, sim_val) in enumerate(top_items, start=1):
            chunk, filename, file_type = rows[row_idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    collection_id=chunk.collection_id,
                    filename=filename,
                    file_type=file_type,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=sim_val,
                    dense_score=sim_val,
                    rank=rank_idx,
                    metadata=dict(chunk.metadata_json or {}),
                    embedding=list(chunk.embedding) if chunk.embedding is not None else None,
                )
            )
        return results
