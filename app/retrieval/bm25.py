"""BM25 lexical keyword retrieval."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk
from app.retrieval.base import RetrievalFilters, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms."""
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Retrieves chunks using BM25Okapi lexical scoring."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        """Compute BM25 scores over filtered indexed chunks and return top-K."""
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        stmt = (
            select(DocumentChunk, Document.filename, Document.file_type)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.status == "indexed")
        )
        if filters:
            if filters.collection_id:
                stmt = stmt.where(DocumentChunk.collection_id == filters.collection_id)
            if filters.document_id:
                stmt = stmt.where(DocumentChunk.document_id == filters.document_id)
            if filters.file_type:
                stmt = stmt.where(Document.file_type == filters.file_type.lower())

        rows = self.db.execute(stmt).all()
        if not rows:
            return []

        corpus_tokens = [tokenize(row[0].content) for row in rows]
        bm25 = BM25Okapi(corpus_tokens)
        # Ensure positive IDF on tiny corpora (e.g., 1-2 chunks where df == N/2 gives idf == 0)
        bm25.idf = {term: max(float(val), 0.1) for term, val in bm25.idf.items()}
        raw_scores = bm25.get_scores(query_tokens)

        max_score = float(max(raw_scores)) if len(raw_scores) > 0 else 0.0
        scored: list[tuple[int, float, float]] = []
        for idx, raw in enumerate(raw_scores):
            raw_val = float(raw)
            if raw_val > 0.0:
                norm_val = raw_val / max_score if max_score > 0 else 0.0
                scored.append((idx, norm_val, raw_val))

        scored.sort(key=lambda item: item[2], reverse=True)
        top_items = scored[:top_k]

        results: list[RetrievedChunk] = []
        for rank_idx, (row_idx, norm_val, raw_val) in enumerate(top_items, start=1):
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
                    score=norm_val,
                    bm25_score=raw_val,
                    rank=rank_idx,
                    metadata=dict(chunk.metadata_json or {}),
                    embedding=list(chunk.embedding) if chunk.embedding is not None else None,
                )
            )
        return results
