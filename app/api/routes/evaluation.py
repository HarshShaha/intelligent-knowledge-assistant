"""RAG evaluation benchmark and experiment comparison REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_optional_llm_client, get_retrieval_engine
from app.api.schemas import EvaluationRunOut, EvaluationRunRequest
from app.core.exceptions import ValidationError
from app.db.repositories import EvaluationRepository
from app.db.session import get_db
from app.evaluation.dataset import BenchmarkSample, load_sample_benchmark
from app.evaluation.runner import EXPERIMENT_PRESETS, EvaluationRunner, ExperimentConfig
from app.llm.base import BaseLLMClient
from app.retrieval.engine import RetrievalEngine

router = APIRouter(prefix="/api/evaluation", tags=["Evaluation"])


@router.get("/presets")
def list_presets() -> dict[str, object]:
    """Return available RAG experiment presets."""
    return {"presets": EXPERIMENT_PRESETS}


@router.get("/sample-dataset")
def get_sample_dataset() -> dict[str, object]:
    """Return the clearly labelled example benchmark dataset."""
    return load_sample_benchmark()


@router.post("/run", response_model=EvaluationRunOut, status_code=status.HTTP_201_CREATED)
def run_evaluation(
    payload: EvaluationRunRequest,
    db: Session = Depends(get_db),
    retrieval_engine: RetrievalEngine = Depends(get_retrieval_engine),
    llm_client: BaseLLMClient | None = Depends(get_optional_llm_client),
) -> EvaluationRunOut:
    """Execute a RAG evaluation experiment and store measured results."""
    preset_cfg = EXPERIMENT_PRESETS.get(payload.preset or "", {})

    config = ExperimentConfig(
        experiment_name=payload.experiment_name,
        strategy=preset_cfg.get("strategy", payload.strategy),
        top_k=payload.top_k,
        candidates_k=payload.candidates_k,
        similarity_threshold=payload.similarity_threshold,
        use_reranker=preset_cfg.get("use_reranker", payload.use_reranker),
        rerank_top_n=payload.rerank_top_n,
        use_mmr=preset_cfg.get("use_mmr", payload.use_mmr),
        use_multi_query=preset_cfg.get("use_multi_query", payload.use_multi_query),
        use_contextual_compression=preset_cfg.get(
            "use_contextual_compression", payload.use_contextual_compression
        ),
        use_faiss_experimental=payload.use_faiss_experimental,
        run_generation=payload.run_generation,
        run_ragas=payload.run_ragas,
        collection_id=payload.collection_id,
    )

    samples = [
        BenchmarkSample(
            question=s.question,
            expected_answer=s.expected_answer,
            relevant_document_ids=s.relevant_document_ids,
            relevant_filenames=s.relevant_filenames,
            relevant_pages=s.relevant_pages,
            relevant_passage=s.relevant_passage,
        )
        for s in payload.samples
    ]

    runner = EvaluationRunner(db, retrieval_engine=retrieval_engine, llm_client=llm_client)
    try:
        run = runner.run(config=config, samples=samples)
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return EvaluationRunOut.model_validate(run, from_attributes=True)


@router.get("/results", response_model=list[EvaluationRunOut])
def list_evaluation_results(db: Session = Depends(get_db)) -> list[EvaluationRunOut]:
    """List all recorded evaluation runs."""
    runs = EvaluationRepository(db).list_all()
    return [EvaluationRunOut.model_validate(r, from_attributes=True) for r in runs]
