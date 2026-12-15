"""Grounded RAG pipeline with citation validation and latency/token tracking."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.llm.base import BaseLLMClient, LLMResponse
from app.llm.openai_compat import OpenAICompatibleLLMClient
from app.llm.prompts import build_rag_prompts
from app.llm.query_rewriter import (
    compress_retrieved_chunks,
    generate_multi_queries,
    rewrite_conversational_query,
)
from app.retrieval.base import RetrievalFilters, RetrievedChunk
from app.retrieval.engine import RetrievalEngine

_CITATION_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)


@dataclass(slots=True)
class SourceCitation:
    """Validated citation linked to a real retrieved chunk."""

    source_number: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None
    chunk_index: int
    score: float
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_number": self.source_number,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "score": round(float(self.score), 4),
            "excerpt": self.excerpt,
        }


@dataclass(slots=True)
class RAGResult:
    """Complete output from the RAG pipeline."""

    answer: str
    citations: list[SourceCitation]
    retrieved_chunks: list[RetrievedChunk]
    rewritten_query: str
    strategy: str
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    model: str
    provider: str
    token_usage: dict[str, Any] = field(default_factory=dict)
    grounded: bool = True


def extract_and_validate_citations(
    answer_text: str,
    included_chunks: list[RetrievedChunk],
) -> list[SourceCitation]:
    """Validate [Source N] references in the answer against actual retrieved chunks."""
    if not included_chunks:
        return []

    cited_numbers: list[int] = []
    for match in _CITATION_RE.findall(answer_text):
        num = int(match)
        if 1 <= num <= len(included_chunks) and num not in cited_numbers:
            cited_numbers.append(num)

    # If the answer is grounded in chunks but omitted inline tags, surface the included sources transparently
    if not cited_numbers:
        cited_numbers = list(range(1, len(included_chunks) + 1))

    citations: list[SourceCitation] = []
    for num in cited_numbers:
        chunk = included_chunks[num - 1]
        excerpt = chunk.content[:280] + ("..." if len(chunk.content) > 280 else "")
        citations.append(
            SourceCitation(
                source_number=num,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
                excerpt=excerpt,
            )
        )
    return citations


class RAGPipeline:
    """Executes retrieval, prompt construction, LLM generation, and citation validation."""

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
        self._llm_client = llm_client

    def _get_llm(self) -> BaseLLMClient:
        if self._llm_client is not None:
            return self._llm_client
        return OpenAICompatibleLLMClient(settings=self.settings)

    def answer(
        self,
        *,
        question: str,
        history: list[dict[str, str]] | None = None,
        collection_id: str | None = None,
        document_id: str | None = None,
        file_type: str | None = None,
        strategy: str | None = None,
        top_k: int | None = None,
        candidates_k: int | None = None,
        similarity_threshold: float | None = None,
        use_reranker: bool = False,
        rerank_top_n: int | None = None,
        use_mmr: bool = False,
        use_query_rewrite: bool = True,
        use_multi_query: bool = False,
        use_contextual_compression: bool = False,
        use_faiss_experimental: bool = False,
        allow_general_knowledge: bool = False,
    ) -> RAGResult:
        total_start = time.perf_counter()
        llm = self._get_llm()

        # 1. Query rewriting for conversational follow-ups
        search_query = question.strip()
        if use_query_rewrite and history:
            search_query = rewrite_conversational_query(search_query, history, llm_client=llm)

        # 2. Optional multi-query expansion
        extra_queries: list[str] | None = None
        if use_multi_query:
            extra_queries = generate_multi_queries(search_query, llm_client=llm)

        # 3. Document retrieval (with metadata/collection filters)
        filters = RetrievalFilters(
            collection_id=collection_id,
            document_id=document_id,
            file_type=file_type,
        )
        ret_result = self.retrieval_engine.retrieve(
            search_query,
            strategy=strategy,
            top_k=top_k,
            candidates_k=candidates_k,
            similarity_threshold=similarity_threshold,
            use_reranker=use_reranker,
            rerank_top_n=rerank_top_n,
            use_mmr=use_mmr,
            extra_queries=extra_queries,
            use_faiss_experimental=use_faiss_experimental,
            filters=filters,
        )
        chunks = ret_result.chunks

        # 4. Optional contextual compression
        if use_contextual_compression and chunks:
            chunks = compress_retrieved_chunks(search_query, chunks)

        # 5. Short-circuit safely if no evidence found & general knowledge disabled
        if not chunks and not allow_general_knowledge:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            return RAGResult(
                answer=(
                    "The uploaded documents do not contain sufficient evidence to answer this "
                    "question. Try uploading relevant documents, selecting a different collection, "
                    "or lowering the similarity threshold."
                ),
                citations=[],
                retrieved_chunks=[],
                rewritten_query=search_query,
                strategy=ret_result.strategy,
                retrieval_latency_ms=ret_result.latency_ms,
                generation_latency_ms=0.0,
                total_latency_ms=total_ms,
                model=llm.model,
                provider=llm.provider,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0},
                grounded=True,
            )

        # 6. Prompt construction within token budget
        context_budget = max(500, self.settings.llm_context_window_tokens - self.settings.llm_max_tokens - 500)
        system_prompt, user_prompt, included_chunks = build_rag_prompts(
            question=question,
            chunks=chunks,
            history=history,
            allow_general_knowledge=allow_general_knowledge,
            context_token_budget=context_budget,
        )

        # 7. LLM generation
        llm_resp: LLMResponse = llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        # 8. Citation extraction & validation
        citations = extract_and_validate_citations(llm_resp.content, included_chunks)
        total_ms = (time.perf_counter() - total_start) * 1000.0

        return RAGResult(
            answer=llm_resp.content,
            citations=citations,
            retrieved_chunks=included_chunks,
            rewritten_query=search_query,
            strategy=ret_result.strategy,
            retrieval_latency_ms=ret_result.latency_ms,
            generation_latency_ms=llm_resp.latency_ms,
            total_latency_ms=total_ms,
            model=llm_resp.model,
            provider=llm_resp.provider,
            token_usage={
                "prompt_tokens": llm_resp.prompt_tokens,
                "completion_tokens": llm_resp.completion_tokens,
                "total_tokens": llm_resp.total_tokens,
                "estimated_cost_usd": llm_resp.estimated_cost_usd,
            },
            grounded=bool(included_chunks),
        )
