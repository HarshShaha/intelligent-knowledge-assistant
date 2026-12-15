"""Unified retrieval engine orchestrating strategies, filters, reranking, and timing."""

from __future__ import annotations

import time
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import ValidationError
from app.db.models import Document, DocumentChunk
from app.embeddings.base import BaseEmbedder
from app.embeddings.sentence_transformer import get_embedder
from app.retrieval.base import RetrievalFilters, RetrievedChunk
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.faiss_store import FaissExperimentalStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.mmr import maximal_marginal_relevance
from app.retrieval.reranker import CrossEncoderReranker, get_reranker
from app.retrieval.rrf import reciprocal_rank_fusion

RETRIEVAL_STRATEGIES: tuple[str, ...] = (
    "dense",
    "bm25",
    "hybrid",
    "hybrid_rrf",
    "mmr",
    "hybrid_rerank",
)


@dataclass(slots=True)
class RetrievalResult:
    """Output of a retrieval run including chunks and latency."""

    chunks: list[RetrievedChunk]
    strategy: str
    latency_ms: float
    backend: str = "database"


class RetrievalEngine:
    """Configurable modular retrieval engine."""

    def __init__(
        self,
        db: Session,
        embedder: BaseEmbedder | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.db = db
        self.settings = get_settings()
        self.embedder = embedder or get_embedder()
        self.reranker = reranker
        self.dense = DenseRetriever(db, self.embedder)
        self.bm25 = BM25Retriever(db)
        self.hybrid = HybridRetriever(self.dense, self.bm25)

    def _get_reranker(self) -> CrossEncoderReranker:
        return self.reranker if self.reranker is not None else get_reranker()

    def retrieve(
        self,
        query: str,
        *,
        strategy: str | None = None,
        top_k: int | None = None,
        candidates_k: int | None = None,
        similarity_threshold: float | None = None,
        use_reranker: bool = False,
        rerank_top_n: int | None = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.65,
        extra_queries: list[str] | None = None,
        use_faiss_experimental: bool = False,
        filters: RetrievalFilters | None = None,
    ) -> RetrievalResult:
        """Execute selected retrieval strategy with optional multi-query, MMR, and reranking."""
        chosen_strategy = (strategy or self.settings.default_retrieval_strategy).lower()
        if chosen_strategy not in RETRIEVAL_STRATEGIES:
            raise ValidationError(
                f"Unknown retrieval strategy '{chosen_strategy}'. "
                f"Available: {', '.join(RETRIEVAL_STRATEGIES)}."
            )

        k = top_k or self.settings.default_top_k
        cand_k = max(candidates_k or self.settings.default_candidates_k, k)
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.settings.default_similarity_threshold
        )
        r_top_n = rerank_top_n or self.settings.default_rerank_top_n

        start = time.perf_counter()
        backend = "faiss_experimental" if use_faiss_experimental else (
            "pgvector" if (self.db.bind is not None and self.db.bind.dialect.name == "postgresql") else "sqlite_numpy"
        )

        queries = [query]
        if extra_queries:
            for q in extra_queries:
                if q.strip() and q.strip() != query.strip():
                    queries.append(q.strip())

        if use_faiss_experimental:
            chunks = self._retrieve_faiss(queries[0], top_k=cand_k if (use_reranker or use_mmr) else k, filters=filters)
        elif len(queries) == 1:
            chunks = self._retrieve_single(
                query=queries[0],
                strategy=chosen_strategy,
                top_k=cand_k if (use_reranker or use_mmr or chosen_strategy == "hybrid_rerank") else k,
                candidates_k=cand_k,
                threshold=threshold,
                filters=filters,
            )
        else:
            per_query_lists = [
                self._retrieve_single(
                    query=q,
                    strategy=chosen_strategy,
                    top_k=cand_k,
                    candidates_k=cand_k,
                    threshold=threshold,
                    filters=filters,
                )
                for q in queries
            ]
            chunks = reciprocal_rank_fusion(
                per_query_lists,
                top_k=cand_k if (use_reranker or use_mmr or chosen_strategy == "hybrid_rerank") else k,
            )

        # Apply MMR if requested explicitly or via mmr strategy (when multi-query/faiss ran)
        if (use_mmr or (chosen_strategy == "mmr" and (len(queries) > 1 or use_faiss_experimental))) and chunks:
            q_vec = self.embedder.embed_query(query)
            chunks = maximal_marginal_relevance(
                q_vec,
                chunks,
                top_k=cand_k if (use_reranker or chosen_strategy == "hybrid_rerank") else k,
                lambda_mult=mmr_lambda,
            )

        # Apply cross-encoder reranking when requested or chosen by strategy
        if (use_reranker or chosen_strategy == "hybrid_rerank") and chunks:
            chunks = self._get_reranker().rerank(query, chunks, top_n=r_top_n)
        else:
            chunks = chunks[:k]

        latency_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResult(
            chunks=chunks,
            strategy=chosen_strategy,
            latency_ms=latency_ms,
            backend=backend,
        )

    def _retrieve_single(
        self,
        *,
        query: str,
        strategy: str,
        top_k: int,
        candidates_k: int,
        threshold: float,
        filters: RetrievalFilters | None,
    ) -> list[RetrievedChunk]:
        if strategy == "dense":
            return self.dense.retrieve(
                query,
                top_k=top_k,
                similarity_threshold=threshold,
                filters=filters,
            )
        if strategy == "bm25":
            return self.bm25.retrieve(query, top_k=top_k, filters=filters)
        if strategy == "hybrid":
            return self.hybrid.retrieve(
                query,
                top_k=top_k,
                candidates_k=candidates_k,
                similarity_threshold=threshold,
                use_rrf=False,
                filters=filters,
            )
        if strategy in {"hybrid_rrf", "hybrid_rerank"}:
            return self.hybrid.retrieve(
                query,
                top_k=top_k,
                candidates_k=candidates_k,
                similarity_threshold=threshold,
                use_rrf=True,
                filters=filters,
            )
        if strategy == "mmr":
            q_vec = self.embedder.embed_query(query)
            cands = self.dense.retrieve(
                query,
                top_k=candidates_k,
                similarity_threshold=threshold,
                filters=filters,
                query_embedding=q_vec,
            )
            return maximal_marginal_relevance(q_vec, cands, top_k=top_k)
        raise ValidationError(f"Unsupported retrieval strategy '{strategy}'.")

    def _retrieve_faiss(
        self,
        query: str,
        *,
        top_k: int,
        filters: RetrievalFilters | None,
    ) -> list[RetrievedChunk]:
        stmt = (
            select(DocumentChunk, Document.filename, Document.file_type)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.status == "indexed")
        )
        rows = self.db.execute(stmt).all()
        payload = [
            {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "collection_id": chunk.collection_id,
                "filename": filename,
                "file_type": file_type,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "metadata": dict(chunk.metadata_json or {}),
                "embedding": list(chunk.embedding),
            }
            for chunk, filename, file_type in rows
        ]
        store = FaissExperimentalStore(dimension=self.settings.embedding_dimension)
        store.build_from_chunks(payload)
        q_vec = self.embedder.embed_query(query)
        return store.search(q_vec, top_k=top_k, filters=filters)
