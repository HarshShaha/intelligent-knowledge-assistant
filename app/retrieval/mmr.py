"""Maximum Marginal Relevance (MMR) for diverse, non-redundant chunk selection."""

from __future__ import annotations

import numpy as np

from app.retrieval.base import RetrievedChunk


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def maximal_marginal_relevance(
    query_embedding: list[float],
    candidates: list[RetrievedChunk],
    *,
    top_k: int = 5,
    lambda_mult: float = 0.65,
) -> list[RetrievedChunk]:
    """Select top_k chunks balancing query relevance and inter-chunk diversity."""
    if not candidates or top_k <= 0:
        return []
    if len(candidates) <= 1 or top_k == 1:
        selected = candidates[:top_k]
        for idx, item in enumerate(selected, start=1):
            item.rank = idx
        return selected

    q_vec = np.asarray(query_embedding, dtype=np.float32)
    with_vecs = [c for c in candidates if c.embedding is not None]
    if len(with_vecs) != len(candidates):
        # Fallback if embeddings are missing
        selected = candidates[:top_k]
        for idx, item in enumerate(selected, start=1):
            item.rank = idx
        return selected

    cand_vecs = [np.asarray(c.embedding, dtype=np.float32) for c in candidates]
    query_sims = [_cosine(q_vec, v) for v in cand_vecs]

    selected_indices: list[int] = []
    remaining = list(range(len(candidates)))

    # Pick highest query similarity first
    best_first = max(remaining, key=lambda i: query_sims[i])
    selected_indices.append(best_first)
    remaining.remove(best_first)

    while remaining and len(selected_indices) < top_k:
        best_idx = -1
        best_mmr = float("-inf")
        for idx in remaining:
            redundancy = max(_cosine(cand_vecs[idx], cand_vecs[s]) for s in selected_indices)
            mmr_score = lambda_mult * query_sims[idx] - (1.0 - lambda_mult) * redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    result: list[RetrievedChunk] = []
    for rank_idx, idx in enumerate(selected_indices, start=1):
        item = candidates[idx]
        item.rank = rank_idx
        result.append(item)
    return result
