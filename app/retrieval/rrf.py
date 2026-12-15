"""Reciprocal Rank Fusion (RRF) for combining multiple ranked retrieval lists."""

from __future__ import annotations

from dataclasses import replace

from app.retrieval.base import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    if k < 1:
        raise ValueError("RRF constant k must be >= 1.")

    fused: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}

    for result_list in ranked_lists:
        for position, item in enumerate(result_list, start=1):
            contribution = 1.0 / (k + position)
            cid = item.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + contribution

            if cid not in fused:
                fused[cid] = replace(item, metadata=dict(item.metadata))
            else:
                existing = fused[cid]
                if existing.dense_score is None and item.dense_score is not None:
                    existing.dense_score = item.dense_score
                if existing.bm25_score is None and item.bm25_score is not None:
                    existing.bm25_score = item.bm25_score
                if existing.embedding is None and item.embedding is not None:
                    existing.embedding = item.embedding

    ordered = sorted(
        fused.values(),
        key=lambda c: rrf_scores[c.chunk_id],
        reverse=True,
    )
    if top_k is not None:
        ordered = ordered[:top_k]

    for idx, item in enumerate(ordered, start=1):
        score = rrf_scores[item.chunk_id]
        item.rrf_score = score
        item.score = score
        item.rank = idx

    return ordered
