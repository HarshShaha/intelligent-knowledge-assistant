"""Hybrid retrieval combining dense semantic and BM25 lexical search."""

from __future__ import annotations

from dataclasses import replace

from app.retrieval.base import RetrievalFilters, RetrievedChunk
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    """Combines dense and BM25 retrieval via weighted fusion or RRF."""

    def __init__(self, dense_retriever: DenseRetriever, bm25_retriever: BM25Retriever) -> None:
        self.dense = dense_retriever
        self.bm25 = bm25_retriever

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidates_k: int = 20,
        similarity_threshold: float = 0.0,
        alpha: float = 0.6,
        use_rrf: bool = True,
        rrf_k: int = 60,
        filters: RetrievalFilters | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve candidates from dense + BM25 and fuse rankings."""
        dense_results = self.dense.retrieve(
            query,
            top_k=candidates_k,
            similarity_threshold=similarity_threshold,
            filters=filters,
            query_embedding=query_embedding,
        )
        bm25_results = self.bm25.retrieve(
            query,
            top_k=candidates_k,
            filters=filters,
        )

        if use_rrf:
            return reciprocal_rank_fusion(
                [dense_results, bm25_results],
                k=rrf_k,
                top_k=top_k,
            )

        return self._weighted_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            alpha=alpha,
            top_k=top_k,
        )

    @staticmethod
    def _weighted_fusion(
        *,
        dense_results: list[RetrievedChunk],
        bm25_results: list[RetrievedChunk],
        alpha: float,
        top_k: int,
    ) -> list[RetrievedChunk]:
        merged: dict[str, RetrievedChunk] = {}

        max_bm25 = max((c.bm25_score or 0.0 for c in bm25_results), default=0.0)

        for item in dense_results:
            merged[item.chunk_id] = replace(item, metadata=dict(item.metadata))

        for item in bm25_results:
            norm_bm25 = (item.bm25_score or 0.0) / max_bm25 if max_bm25 > 0 else 0.0
            if item.chunk_id not in merged:
                copy_item = replace(item, metadata=dict(item.metadata))
                copy_item.score = (1.0 - alpha) * norm_bm25
                merged[item.chunk_id] = copy_item
            else:
                existing = merged[item.chunk_id]
                existing.bm25_score = item.bm25_score
                dense_part = existing.dense_score or 0.0
                existing.score = alpha * dense_part + (1.0 - alpha) * norm_bm25

        for item in merged.values():
            if item.bm25_score is None:
                item.score = alpha * (item.dense_score or 0.0)

        ordered = sorted(merged.values(), key=lambda c: c.score, reverse=True)[:top_k]
        for idx, item in enumerate(ordered, start=1):
            item.rank = idx
        return ordered
