"""Tests for Dense, BM25, Hybrid, RRF, MMR, and Cross-Encoder Reranking."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.repositories import CollectionRepository
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.retrieval.base import RetrievalFilters, RetrievedChunk
from app.retrieval.engine import RetrievalEngine
from app.retrieval.mmr import maximal_marginal_relevance
from app.retrieval.rrf import reciprocal_rank_fusion


def _seed_docs(db_session: Session, test_embedder) -> str:
    col = CollectionRepository(db_session).get_by_name("General Knowledge")
    assert col is not None
    pipeline = DocumentIngestionPipeline(db_session, embedder=test_embedder)
    pipeline.ingest_sync(
        filename="pgvector_guide.md",
        content=(
            b"PostgreSQL with pgvector enables HNSW approximate nearest neighbor vector search. "
            b"Cosine distance queries scale cleanly across millions of embeddings."
        ),
        collection_id=col.id,
    )
    pipeline.ingest_sync(
        filename="bm25_notes.txt",
        content=(
            b"BM25 keyword retrieval excels at exact identifier matching like ERROR_CODE_9942 "
            b"and rare technical acronyms."
        ),
        collection_id=col.id,
    )
    return col.id


def test_dense_bm25_hybrid_rrf_and_rerank(db_session: Session, test_embedder, test_reranker) -> None:
    col_id = _seed_docs(db_session, test_embedder)
    engine = RetrievalEngine(db_session, embedder=test_embedder, reranker=test_reranker)
    filters = RetrievalFilters(collection_id=col_id)

    dense_res = engine.retrieve("pgvector HNSW cosine distance", strategy="dense", top_k=2, similarity_threshold=0.0, filters=filters)
    assert len(dense_res.chunks) >= 1
    assert dense_res.chunks[0].filename == "pgvector_guide.md"

    bm25_res = engine.retrieve("ERROR_CODE_9942", strategy="bm25", top_k=2, filters=filters)
    assert len(bm25_res.chunks) == 1
    assert bm25_res.chunks[0].filename == "bm25_notes.txt"
    assert bm25_res.chunks[0].bm25_score is not None

    hybrid_res = engine.retrieve("pgvector ERROR_CODE_9942", strategy="hybrid", top_k=2, similarity_threshold=0.0, filters=filters)
    assert len(hybrid_res.chunks) == 2

    rrf_res = engine.retrieve("pgvector HNSW", strategy="hybrid_rrf", top_k=2, similarity_threshold=0.0, filters=filters)
    assert len(rrf_res.chunks) >= 1
    assert rrf_res.chunks[0].rrf_score is not None

    rerank_res = engine.retrieve("ERROR_CODE_9942 identifier", strategy="hybrid_rerank", top_k=2, similarity_threshold=0.0, use_reranker=True, rerank_top_n=2, filters=filters)
    assert len(rerank_res.chunks) >= 1
    assert rerank_res.chunks[0].rerank_score is not None
    assert rerank_res.chunks[0].filename == "bm25_notes.txt"


def test_rrf_combines_ranks_correctly() -> None:
    c1 = RetrievedChunk("c1", "d1", "col", "a.txt", "txt", 1, 0, "first", 0.9, dense_score=0.9)
    c2 = RetrievedChunk("c2", "d2", "col", "b.txt", "txt", 1, 0, "second", 0.8, dense_score=0.8)
    c2_bm = RetrievedChunk("c2", "d2", "col", "b.txt", "txt", 1, 0, "second", 1.0, bm25_score=5.0)
    c1_bm = RetrievedChunk("c1", "d1", "col", "a.txt", "txt", 1, 0, "first", 0.5, bm25_score=2.0)

    fused = reciprocal_rank_fusion([[c1, c2], [c2_bm, c1_bm]], k=60, top_k=2)
    assert len(fused) == 2
    assert fused[0].dense_score is not None
    assert fused[0].bm25_score is not None
    assert fused[0].rrf_score is not None


def test_mmr_diversity_selection() -> None:
    q = [1.0, 0.0, 0.0]
    near_dup_1 = RetrievedChunk("1", "d1", "c", "a.txt", "txt", 1, 0, "dup1", 0.99, embedding=[0.99, 0.1, 0.0])
    near_dup_2 = RetrievedChunk("2", "d1", "c", "a.txt", "txt", 1, 1, "dup2", 0.98, embedding=[0.98, 0.11, 0.0])
    diverse = RetrievedChunk("3", "d2", "c", "b.txt", "txt", 1, 0, "div", 0.80, embedding=[0.65, -0.75, 0.0])

    selected = maximal_marginal_relevance(q, [near_dup_1, near_dup_2, diverse], top_k=2, lambda_mult=0.5)
    selected_ids = [c.chunk_id for c in selected]
    assert "1" in selected_ids
    assert "3" in selected_ids
