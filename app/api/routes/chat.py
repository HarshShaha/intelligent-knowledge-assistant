"""Chat, retrieval inspector, and conversation history REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_optional_llm_client, get_retrieval_engine
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    CitationOut,
    ConversationDetailOut,
    ConversationOut,
    MessageOut,
    RetrievedChunkOut,
    RetrieveInspectRequest,
    RetrieveInspectResponse,
)
from app.core.exceptions import (
    LLMConfigurationError,
    LLMProviderError,
    NotFoundError,
    ValidationError,
)
from app.db.repositories import ConversationRepository
from app.db.session import get_db
from app.llm.base import BaseLLMClient
from app.rag.conversation import ConversationalRAGService
from app.retrieval.base import RetrievalFilters
from app.retrieval.engine import RetrievalEngine

router = APIRouter(tags=["Chat & Retrieval"])


@router.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    retrieval_engine: RetrievalEngine = Depends(get_retrieval_engine),
    llm_client: BaseLLMClient | None = Depends(get_optional_llm_client),
) -> ChatResponse:
    """Answer a question using conversational grounded RAG."""
    service = ConversationalRAGService(
        db,
        retrieval_engine=retrieval_engine,
        llm_client=llm_client,
    )
    try:
        turn = service.chat(
            question=payload.question,
            conversation_id=payload.conversation_id,
            collection_id=payload.collection_id,
            document_id=payload.document_id,
            file_type=payload.file_type,
            strategy=payload.strategy,
            top_k=payload.top_k,
            candidates_k=payload.candidates_k,
            similarity_threshold=payload.similarity_threshold,
            use_reranker=payload.use_reranker,
            rerank_top_n=payload.rerank_top_n,
            use_mmr=payload.use_mmr,
            use_query_rewrite=payload.use_query_rewrite,
            use_multi_query=payload.use_multi_query,
            use_contextual_compression=payload.use_contextual_compression,
            use_faiss_experimental=payload.use_faiss_experimental,
            allow_general_knowledge=payload.allow_general_knowledge,
        )
    except NotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LLMProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    res = turn.rag_result
    return ChatResponse(
        conversation_id=turn.conversation_id,
        message_id=turn.message_id,
        answer=res.answer,
        rewritten_query=res.rewritten_query,
        strategy=res.strategy,
        citations=[CitationOut(**c.to_dict()) for c in res.citations],
        retrieved_chunks=[RetrievedChunkOut(**c.to_dict()) for c in res.retrieved_chunks],
        retrieval_latency_ms=round(res.retrieval_latency_ms, 2),
        generation_latency_ms=round(res.generation_latency_ms, 2),
        total_latency_ms=round(res.total_latency_ms, 2),
        model=res.model,
        provider=res.provider,
        token_usage=res.token_usage,
        grounded=res.grounded,
    )


@router.post("/api/retrieve", response_model=RetrieveInspectResponse)
def retrieve_inspector(
    payload: RetrieveInspectRequest,
    retrieval_engine: RetrievalEngine = Depends(get_retrieval_engine),
) -> RetrieveInspectResponse:
    """Inspect retrieved chunks, rankings, and per-stage scores without invoking an LLM."""
    try:
        res = retrieval_engine.retrieve(
            payload.query,
            strategy=payload.strategy,
            top_k=payload.top_k,
            candidates_k=payload.candidates_k,
            similarity_threshold=payload.similarity_threshold,
            use_reranker=payload.use_reranker,
            rerank_top_n=payload.rerank_top_n,
            use_mmr=payload.use_mmr,
            use_faiss_experimental=payload.use_faiss_experimental,
            filters=RetrievalFilters(
                collection_id=payload.collection_id,
                document_id=payload.document_id,
                file_type=payload.file_type,
            ),
        )
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return RetrieveInspectResponse(
        query=payload.query,
        strategy=res.strategy,
        backend=res.backend,
        latency_ms=round(res.latency_ms, 2),
        chunks=[RetrievedChunkOut(**c.to_dict()) for c in res.chunks],
    )


@router.get("/api/conversations", response_model=list[ConversationOut])
def list_conversations(db: Session = Depends(get_db)) -> list[ConversationOut]:
    """List saved conversations ordered by most recent activity."""
    convs = ConversationRepository(db).list_all()
    return [ConversationOut.model_validate(c, from_attributes=True) for c in convs]


@router.get("/api/conversations/{conversation_id}", response_model=ConversationDetailOut)
def get_conversation(conversation_id: str, db: Session = Depends(get_db)) -> ConversationDetailOut:
    """Retrieve a conversation and its full message history."""
    repo = ConversationRepository(db)
    conv = repo.get(conversation_id)
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    msgs = repo.get_messages(conversation_id)
    return ConversationDetailOut(
        id=conv.id,
        title=conv.title,
        collection_id=conv.collection_id,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[MessageOut.model_validate(m, from_attributes=True) for m in msgs],
    )


@router.delete("/api/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conversation_id: str, db: Session = Depends(get_db)) -> Response:
    """Delete a conversation and all its messages."""
    try:
        ConversationRepository(db).delete(conversation_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
