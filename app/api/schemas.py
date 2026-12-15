"""Pydantic request and response schemas for the FastAPI REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class CollectionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)


class CollectionOut(BaseModel):
    id: str
    name: str
    description: str | None
    document_count: int = 0
    created_at: datetime


class DocumentOut(BaseModel):
    id: str
    collection_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    file_hash: str
    status: str
    error_message: str | None = None
    page_count: int
    chunk_count: int
    chunk_strategy: str
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class UploadResponse(BaseModel):
    uploaded: list[DocumentOut]
    errors: list[dict[str, str]] = Field(default_factory=list)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    conversation_id: str | None = None
    collection_id: str | None = None
    document_id: str | None = None
    file_type: str | None = None
    strategy: Literal["dense", "bm25", "hybrid", "hybrid_rrf", "mmr", "hybrid_rerank"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    candidates_k: int | None = Field(default=None, ge=1, le=200)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    use_reranker: bool = False
    rerank_top_n: int | None = Field(default=None, ge=1, le=50)
    use_mmr: bool = False
    use_query_rewrite: bool = True
    use_multi_query: bool = False
    use_contextual_compression: bool = False
    use_faiss_experimental: bool = False
    allow_general_knowledge: bool = False


class CitationOut(BaseModel):
    source_number: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None
    chunk_index: int
    score: float
    excerpt: str


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    document_id: str
    collection_id: str
    filename: str
    file_type: str
    page_number: int | None
    chunk_index: int
    content: str
    score: float
    rank: int
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    answer: str
    rewritten_query: str
    strategy: str
    citations: list[CitationOut]
    retrieved_chunks: list[RetrievedChunkOut]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    model: str
    provider: str
    token_usage: dict[str, Any] = Field(default_factory=dict)
    grounded: bool


class RetrieveInspectRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    collection_id: str | None = None
    document_id: str | None = None
    file_type: str | None = None
    strategy: Literal["dense", "bm25", "hybrid", "hybrid_rrf", "mmr", "hybrid_rerank"] = "hybrid_rrf"
    top_k: int = Field(default=5, ge=1, le=50)
    candidates_k: int = Field(default=20, ge=1, le=200)
    similarity_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    use_reranker: bool = False
    rerank_top_n: int = Field(default=5, ge=1, le=50)
    use_mmr: bool = False
    use_faiss_experimental: bool = False


class RetrieveInspectResponse(BaseModel):
    query: str
    strategy: str
    backend: str
    latency_ms: float
    chunks: list[RetrievedChunkOut]


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    rewritten_query: str | None = None
    citations_json: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks_json: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_strategy: str | None = None
    latency_ms: float | None = None
    token_usage_json: dict[str, Any] | None = None
    created_at: datetime


class ConversationOut(BaseModel):
    id: str
    title: str
    collection_id: str | None
    created_at: datetime
    updated_at: datetime


class ConversationDetailOut(ConversationOut):
    messages: list[MessageOut] = Field(default_factory=list)


class BenchmarkSampleIn(BaseModel):
    question: str = Field(..., min_length=1)
    expected_answer: str = Field(default="")
    relevant_document_ids: list[str] = Field(default_factory=list)
    relevant_filenames: list[str] = Field(default_factory=list)
    relevant_pages: list[int] = Field(default_factory=list)
    relevant_passage: str | None = None


class EvaluationRunRequest(BaseModel):
    experiment_name: str = Field(..., min_length=1, max_length=120)
    preset: str | None = None
    collection_id: str | None = None
    strategy: Literal["dense", "bm25", "hybrid", "hybrid_rrf", "mmr", "hybrid_rerank"] = "hybrid_rrf"
    top_k: int = Field(default=5, ge=1, le=50)
    candidates_k: int = Field(default=20, ge=1, le=200)
    similarity_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    use_reranker: bool = False
    rerank_top_n: int = Field(default=5, ge=1, le=50)
    use_mmr: bool = False
    use_multi_query: bool = False
    use_contextual_compression: bool = False
    use_faiss_experimental: bool = False
    run_generation: bool = True
    run_ragas: bool = True
    samples: list[BenchmarkSampleIn] = Field(..., min_length=1)


class EvaluationRunOut(BaseModel):
    id: str
    experiment_name: str
    collection_id: str | None
    config_json: dict[str, Any]
    retrieval_metrics_json: dict[str, Any] | None
    ragas_metrics_json: dict[str, Any] | None
    performance_metrics_json: dict[str, Any] | None
    per_sample_results_json: list[dict[str, Any]]
    status: str
    notes: str | None = None
    created_at: datetime


class RuntimeSettingsUpdate(BaseModel):
    llm_provider: Literal["openai", "ollama", "openai_compatible"] | None = None
    llm_model: str | None = Field(default=None, min_length=1, max_length=120)
    default_chunk_strategy: Literal["fixed", "recursive", "sentence"] | None = None
    default_chunk_size: int | None = Field(default=None, ge=100, le=8000)
    default_chunk_overlap: int | None = Field(default=None, ge=0, le=2000)
    default_retrieval_strategy: Literal[
        "dense", "bm25", "hybrid", "hybrid_rrf", "mmr", "hybrid_rerank"
    ] | None = None
    default_top_k: int | None = Field(default=None, ge=1, le=50)
    default_similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    default_rerank_top_n: int | None = Field(default=None, ge=1, le=50)
