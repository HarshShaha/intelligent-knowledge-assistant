"""RAGAS evaluation integration for generation & context quality metrics."""

from __future__ import annotations

from typing import Any

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def evaluate_with_ragas(
    samples: list[dict[str, Any]],
    *,
    settings: Settings | None = None,
) -> tuple[dict[str, float | None], str | None]:
    """Run RAGAS Faithfulness, Answer Relevancy, Context Precision, and Context Recall.

    Returns (metrics_dict, note). Never fabricates scores when LLM evaluation cannot run.
    """
    cfg = settings or get_settings()
    empty_metrics: dict[str, float | None] = {
        "faithfulness": None,
        "answer_relevancy": None,
        "context_precision": None,
        "context_recall": None,
    }

    if not samples:
        return empty_metrics, "No generated samples available for RAGAS evaluation."

    if cfg.llm_provider != "ollama" and not cfg.has_api_key:
        return (
            empty_metrics,
            "RAGAS generation metrics skipped: LLM_API_KEY is not configured.",
        )

    try:
        from datasets import Dataset
        from langchain_openai import ChatOpenAI
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        api_key = (
            "ollama"
            if cfg.llm_provider == "ollama"
            else cfg.llm_api_key.get_secret_value()  # type: ignore[union-attr]
        )
        base_url = cfg.ollama_base_url if cfg.llm_provider == "ollama" else cfg.llm_base_url
        model_name = cfg.ollama_model if cfg.llm_provider == "ollama" else cfg.llm_model

        chat_llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0.0,
        )
        ragas_llm = LangchainLLMWrapper(chat_llm)

        # Wrap local SentenceTransformer via lightweight adapter compatible with LangChain Embeddings
        from app.embeddings.sentence_transformer import get_embedder

        local_embedder = get_embedder(cfg.embedding_model, cfg.embedding_dimension)

        class _LocalLCEmbeddings:
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return local_embedder.embed_documents(texts)

            def embed_query(self, text: str) -> list[float]:
                return local_embedder.embed_query(text)

        ragas_embeddings = LangchainEmbeddingsWrapper(_LocalLCEmbeddings())  # type: ignore[arg-type]

        dataset = Dataset.from_dict(
            {
                "question": [s["question"] for s in samples],
                "answer": [s["generated_answer"] for s in samples],
                "contexts": [s["retrieved_contexts"] for s in samples],
                "ground_truth": [s["expected_answer"] for s in samples],
            }
        )

        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            raise_exceptions=False,
        )
        df = result.to_pandas()

        def _safe_mean(col: str) -> float | None:
            if col not in df.columns:
                return None
            valid = df[col].dropna()
            return round(float(valid.mean()), 4) if len(valid) > 0 else None

        metrics = {
            "faithfulness": _safe_mean("faithfulness"),
            "answer_relevancy": _safe_mean("answer_relevancy"),
            "context_precision": _safe_mean("context_precision"),
            "context_recall": _safe_mean("context_recall"),
        }
        return metrics, None
    except Exception as exc:
        logger.warning("RAGAS evaluation failed cleanly: %s", exc)
        return empty_metrics, f"RAGAS evaluation could not complete: {exc}"
