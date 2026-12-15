"""Information retrieval evaluation metrics: Precision@K, Recall@K, MRR, and NDCG@K."""

from __future__ import annotations

import math
from collections.abc import Sequence


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float | None:
    """Fraction of top-K retrieved items that are relevant. Returns None if relevant is empty."""
    if not relevant:
        return None
    if k <= 0:
        return 0.0
    top_k = list(retrieved)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(top_k)


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float | None:
    """Fraction of all relevant items retrieved in top-K. Returns None if relevant is empty."""
    if not relevant:
        return None
    if k <= 0:
        return 0.0
    top_k_unique = set(list(retrieved)[:k])
    hits = len(top_k_unique & relevant)
    return hits / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float | None:
    """Reciprocal of the 1-based rank of the first relevant item."""
    if not relevant:
        return None
    for idx, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float | None:
    """Normalized Discounted Cumulative Gain at K with binary relevance."""
    if not relevant:
        return None
    if k <= 0:
        return 0.0
    top_k = list(retrieved)[:k]
    dcg = 0.0
    seen: set[str] = set()
    for idx, item in enumerate(top_k, start=1):
        # Count each unique relevant doc once to prevent duplicate chunks from inflating > 1.0
        if item in relevant and item not in seen:
            dcg += 1.0 / math.log2(idx + 1)
            seen.add(item)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def aggregate_retrieval_metrics(
    per_query_metrics: list[dict[str, float | None]],
) -> dict[str, float | None]:
    """Average non-None retrieval metrics across queries; preserve None when no ground truth exists."""
    keys = ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k")
    aggregated: dict[str, float | None] = {}
    for key in keys:
        vals = [row[key] for row in per_query_metrics if row.get(key) is not None]
        aggregated[key] = round(sum(vals) / len(vals), 4) if vals else None
    return aggregated
