"""Reproducible RAG experiment runner comparing retrieval and generation configurations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import LLMConfigurationError, LLMProviderError
from app.core.logging import get_logger
from app.db.models import EvaluationRun
from app.db.repositories import ActivityRepository, EvaluationRepository
from app.evaluation.dataset import BenchmarkSample
from app.evaluation.metrics import (
    aggregate_retrieval_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.evaluation.ragas_eval import evaluate_with_ragas
from app.llm.base import BaseLLMClient
from app.rag.pipeline import RAGPipeline
from app.retrieval.base import RetrievalFilters
from app.retrieval.engine import RetrievalEngine

logger = get_logger(__name__)

EXPERIMENT_PRESETS: dict[str, dict[str, Any]] = {
    "Experiment 1: Basic Dense RAG": {
        "strategy": "dense",
        "use_reranker": False,
        "use_mmr": False,
        "use_multi_query": False,
        "use_contextual_compression": False,
    },
    "Experiment 2: BM25 RAG": {
        "strategy": "bm25",
        "use_reranker": False,
        "use_mmr": False,
        "use_multi_query": False,
        "use_contextual_compression": False,
    },
    "Experiment 3: Hybrid RAG": {
        "strategy": "hybrid",
        "use_reranker": False,
        "use_mmr": False,
        "use_multi_query": False,
        "use_contextual_compression": False,
    },
    "Experiment 4: Hybrid RAG + Reranking": {
        "strategy": "hybrid_rrf",
        "use_reranker": True,
        "use_mmr": False,
        "use_multi_query": False,
        "use_contextual_compression": False,
    },
    "Experiment 5: Advanced RAG": {
        "strategy": "hybrid_rerank",
        "use_reranker": True,
        "use_mmr": True,
        "use_multi_query": True,
        "use_contextual_compression": True,
    },
}


@dataclass(slots=True)
class ExperimentConfig:
    """Reproducible configuration for a single RAG benchmark run."""

    experiment_name: str
    strategy: str = "hybrid_rrf"
    top_k: int = 5
    candidates_k: int = 20
    similarity_threshold: float = 0.0
    use_reranker: bool = False
    rerank_top_n: int = 5
    use_mmr: bool = False
    use_multi_query: bool = False
    use_contextual_compression: bool = False
    use_faiss_experimental: bool = False
    run_generation: bool = True
    run_ragas: bool = True
    collection_id: str | None = None


class EvaluationRunner:
    """Executes benchmark experiments and persists measured metrics."""

    def __init__(
        self,
        db: Session,
        *,
        retrieval_engine: RetrievalEngine | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        self.db = db
        self.settings = get_settings()
        self.retrieval_engine = retrieval_engine or RetrievalEngine(db)
        self.llm_client = llm_client
        self.rag_pipeline = RAGPipeline(
            db,
            retrieval_engine=self.retrieval_engine,
            llm_client=llm_client,
        )
        self.repo = EvaluationRepository(db)
        self.activities = ActivityRepository(db)

    def run(
        self,
        *,
        config: ExperimentConfig,
        samples: list[BenchmarkSample],
    ) -> EvaluationRun:
        """Run evaluation across benchmark samples and store measured results."""
        per_query_ir: list[dict[str, float | None]] = []
        per_sample_rows: list[dict[str, Any]] = []
        ragas_inputs: list[dict[str, Any]] = []

        ret_latencies: list[float] = []
        gen_latencies: list[float] = []
        total_latencies: list[float] = []
        total_tokens = 0
        total_cost = 0.0
        has_cost = False
        notes: list[str] = []

        for sample in samples:
            # Run retrieval or full RAG
            gen_answer: str | None = None
            gen_latency_ms: float | None = None
            sample_tokens = 0

            if config.run_generation:
                try:
                    rag_res = self.rag_pipeline.answer(
                        question=sample.question,
                        collection_id=config.collection_id,
                        strategy=config.strategy,
                        top_k=config.top_k,
                        candidates_k=config.candidates_k,
                        similarity_threshold=config.similarity_threshold,
                        use_reranker=config.use_reranker,
                        rerank_top_n=config.rerank_top_n,
                        use_mmr=config.use_mmr,
                        use_query_rewrite=False,
                        use_multi_query=config.use_multi_query,
                        use_contextual_compression=config.use_contextual_compression,
                        use_faiss_experimental=config.use_faiss_experimental,
                    )
                    chunks = rag_res.retrieved_chunks
                    ret_latency_ms = rag_res.retrieval_latency_ms
                    gen_latency_ms = rag_res.generation_latency_ms
                    total_latency_ms = rag_res.total_latency_ms
                    gen_answer = rag_res.answer
                    sample_tokens = int(rag_res.token_usage.get("total_tokens", 0) or 0)
                    total_tokens += sample_tokens
                    sample_cost = rag_res.token_usage.get("estimated_cost_usd")
                    if sample_cost is not None:
                        total_cost += float(sample_cost)
                        has_cost = True
                except (LLMConfigurationError, LLMProviderError) as exc:
                    if str(exc) not in notes:
                        notes.append(f"Generation skipped: {exc}")
                    ret_only = self.retrieval_engine.retrieve(
                        sample.question,
                        strategy=config.strategy,
                        top_k=config.top_k,
                        candidates_k=config.candidates_k,
                        similarity_threshold=config.similarity_threshold,
                        use_reranker=config.use_reranker,
                        rerank_top_n=config.rerank_top_n,
                        use_mmr=config.use_mmr,
                        use_faiss_experimental=config.use_faiss_experimental,
                        filters=RetrievalFilters(collection_id=config.collection_id),
                    )
                    chunks = ret_only.chunks
                    ret_latency_ms = ret_only.latency_ms
                    total_latency_ms = ret_only.latency_ms
            else:
                ret_only = self.retrieval_engine.retrieve(
                    sample.question,
                    strategy=config.strategy,
                    top_k=config.top_k,
                    candidates_k=config.candidates_k,
                    similarity_threshold=config.similarity_threshold,
                    use_reranker=config.use_reranker,
                    rerank_top_n=config.rerank_top_n,
                    use_mmr=config.use_mmr,
                    use_faiss_experimental=config.use_faiss_experimental,
                    filters=RetrievalFilters(collection_id=config.collection_id),
                )
                chunks = ret_only.chunks
                ret_latency_ms = ret_only.latency_ms
                total_latency_ms = ret_only.latency_ms

            ret_latencies.append(ret_latency_ms)
            total_latencies.append(total_latency_ms)
            if gen_latency_ms is not None:
                gen_latencies.append(gen_latency_ms)

            # Determine retrieved identifiers matching ground truth (IDs or filenames)
            if sample.relevant_document_ids:
                retrieved_keys = [c.document_id for c in chunks]
                relevant_set = set(sample.relevant_document_ids)
            elif sample.relevant_filenames:
                retrieved_keys = [c.filename for c in chunks]
                relevant_set = set(sample.relevant_filenames)
            else:
                retrieved_keys = [c.document_id for c in chunks]
                relevant_set = set()

            p_k = precision_at_k(retrieved_keys, relevant_set, config.top_k)
            r_k = recall_at_k(retrieved_keys, relevant_set, config.top_k)
            rr = reciprocal_rank(retrieved_keys, relevant_set)
            ndcg = ndcg_at_k(retrieved_keys, relevant_set, config.top_k)
            per_query_ir.append(
                {
                    "precision_at_k": p_k,
                    "recall_at_k": r_k,
                    "mrr": rr,
                    "ndcg_at_k": ndcg,
                }
            )

            contexts = [c.content for c in chunks]
            if gen_answer is not None:
                ragas_inputs.append(
                    {
                        "question": sample.question,
                        "expected_answer": sample.expected_answer,
                        "generated_answer": gen_answer,
                        "retrieved_contexts": contexts,
                    }
                )

            per_sample_rows.append(
                {
                    "question": sample.question,
                    "expected_answer": sample.expected_answer,
                    "generated_answer": gen_answer,
                    "retrieved_contexts": contexts,
                    "retrieved_sources": [
                        {"filename": c.filename, "page_number": c.page_number, "score": round(c.score, 4)}
                        for c in chunks
                    ],
                    "precision_at_k": p_k,
                    "recall_at_k": r_k,
                    "mrr": rr,
                    "ndcg_at_k": ndcg,
                    "retrieval_latency_ms": round(ret_latency_ms, 2),
                    "generation_latency_ms": round(gen_latency_ms, 2) if gen_latency_ms is not None else None,
                    "tokens": sample_tokens,
                }
            )

        retrieval_summary = aggregate_retrieval_metrics(per_query_ir)

        ragas_summary: dict[str, float | None] = {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
        }
        if config.run_ragas and ragas_inputs:
            ragas_summary, ragas_note = evaluate_with_ragas(ragas_inputs, settings=self.settings)
            if ragas_note:
                notes.append(ragas_note)
        elif not ragas_inputs:
            notes.append("RAGAS metrics unavailable because no LLM responses were generated.")

        perf_summary = {
            "sample_count": len(samples),
            "avg_retrieval_latency_ms": round(sum(ret_latencies) / len(ret_latencies), 2) if ret_latencies else None,
            "avg_generation_latency_ms": round(sum(gen_latencies) / len(gen_latencies), 2) if gen_latencies else None,
            "avg_total_latency_ms": round(sum(total_latencies) / len(total_latencies), 2) if total_latencies else None,
            "total_tokens": total_tokens if gen_latencies else None,
            "estimated_cost_usd": round(total_cost, 6) if has_cost else None,
        }

        config_record = {
            "strategy": config.strategy,
            "top_k": config.top_k,
            "candidates_k": config.candidates_k,
            "similarity_threshold": config.similarity_threshold,
            "use_reranker": config.use_reranker,
            "rerank_top_n": config.rerank_top_n,
            "use_mmr": config.use_mmr,
            "use_multi_query": config.use_multi_query,
            "use_contextual_compression": config.use_contextual_compression,
            "use_faiss_experimental": config.use_faiss_experimental,
            "embedding_model": self.settings.embedding_model,
            "reranker_model": self.settings.reranker_model if config.use_reranker else None,
            "llm_provider": self.settings.llm_provider,
            "llm_model": (
                self.settings.ollama_model
                if self.settings.llm_provider == "ollama"
                else self.settings.llm_model
            ),
            "chunk_strategy": self.settings.default_chunk_strategy,
            "chunk_size": self.settings.default_chunk_size,
            "chunk_overlap": self.settings.default_chunk_overlap,
        }

        status = "completed" if not notes else "partial"
        run = self.repo.create(
            experiment_name=config.experiment_name,
            collection_id=config.collection_id,
            config_json=config_record,
            retrieval_metrics_json=retrieval_summary,
            ragas_metrics_json=ragas_summary,
            performance_metrics_json=perf_summary,
            per_sample_results_json=per_sample_rows,
            status=status,
            notes=" | ".join(notes) if notes else None,
        )
        self.activities.log(
            "evaluation_run",
            f"Completed evaluation '{config.experiment_name}' ({len(samples)} samples, status={status}).",
            {"evaluation_id": run.id, "strategy": config.strategy},
        )
        return run
