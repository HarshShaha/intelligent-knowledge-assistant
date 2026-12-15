"""Tests for IR evaluation metrics and EvaluationRunner."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from app.db.repositories import CollectionRepository
from app.evaluation.dataset import BenchmarkSample
from app.evaluation.metrics import (
    aggregate_retrieval_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.evaluation.runner import EvaluationRunner, ExperimentConfig
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.retrieval.engine import RetrievalEngine


def test_ir_metrics_exact_calculations() -> None:
    retrieved = ["d2", "d1", "d3", "d4"]
    relevant = {"d1", "d4"}

    assert precision_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 4) == pytest.approx(1.0)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    ndcg = ndcg_at_k(retrieved, relevant, 4)
    assert ndcg is not None and 0.0 < ndcg < 1.0


def test_missing_ground_truth_returns_none_not_zero() -> None:
    assert precision_at_k(["d1"], set(), 3) is None
    assert recall_at_k(["d1"], set(), 3) is None
    assert reciprocal_rank(["d1"], set()) is None
    assert ndcg_at_k(["d1"], set(), 3) is None
    agg = aggregate_retrieval_metrics([{"precision_at_k": None, "recall_at_k": None, "mrr": None, "ndcg_at_k": None}])
    assert agg["precision_at_k"] is None


def test_evaluation_runner_persists_measured_results(
    db_session: Session, test_embedder, mock_llm
) -> None:
    col = CollectionRepository(db_session).get_by_name("General Knowledge")
    assert col is not None
    DocumentIngestionPipeline(db_session, embedder=test_embedder).ingest_sync(
        filename="eval_ref.md",
        content=b"Reciprocal Rank Fusion combines ranked lists from dense and BM25 retrievers.",
        collection_id=col.id,
    )
    engine = RetrievalEngine(db_session, embedder=test_embedder)
    runner = EvaluationRunner(db_session, retrieval_engine=engine, llm_client=mock_llm)

    run = runner.run(
        config=ExperimentConfig(
            experiment_name="Unit Eval Test",
            strategy="hybrid_rrf",
            top_k=3,
            run_generation=True,
            run_ragas=False,
            collection_id=col.id,
        ),
        samples=[
            BenchmarkSample(
                question="How does Reciprocal Rank Fusion work?",
                expected_answer="It combines dense and BM25 rankings.",
                relevant_filenames=["eval_ref.md"],
            )
        ],
    )
    assert run.retrieval_metrics_json is not None
    assert run.retrieval_metrics_json["recall_at_k"] == 1.0
    assert run.performance_metrics_json is not None
    assert run.performance_metrics_json["total_tokens"] == 144
    # RAGAS was not executed, so values must remain None (never fabricated)
    assert run.ragas_metrics_json is not None
    assert run.ragas_metrics_json["faithfulness"] is None
