"""Conversational RAG service preserving session history and collection boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.models import Conversation
from app.db.repositories import ActivityRepository, CollectionRepository, ConversationRepository
from app.llm.base import BaseLLMClient
from app.rag.pipeline import RAGPipeline, RAGResult
from app.retrieval.engine import RetrievalEngine


@dataclass(slots=True)
class ConversationalTurnResult:
    """Persisted conversational turn output."""

    conversation_id: str
    message_id: str
    rag_result: RAGResult


class ConversationalRAGService:
    """Manages multi-turn conversational sessions over document collections."""

    def __init__(
        self,
        db: Session,
        *,
        retrieval_engine: RetrievalEngine | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        self.db = db
        self.conversations = ConversationRepository(db)
        self.collections = CollectionRepository(db)
        self.activities = ActivityRepository(db)
        self.pipeline = RAGPipeline(
            db,
            retrieval_engine=retrieval_engine,
            llm_client=llm_client,
        )

    def chat(
        self,
        *,
        question: str,
        conversation_id: str | None = None,
        collection_id: str | None = None,
        **rag_kwargs: Any,
    ) -> ConversationalTurnResult:
        """Execute a conversational RAG turn, persisting user & assistant messages."""
        conv: Conversation | None = None
        if conversation_id:
            conv = self.conversations.get(conversation_id)
            if conv is None:
                raise NotFoundError(f"Conversation '{conversation_id}' not found.")
            # Preserve collection restriction from the conversation if not overridden
            effective_collection_id = collection_id if collection_id is not None else conv.collection_id
        else:
            if collection_id is not None and self.collections.get(collection_id) is None:
                raise NotFoundError(f"Collection '{collection_id}' not found.")
            title = question.strip()[:60] + ("..." if len(question.strip()) > 60 else "")
            conv = self.conversations.create(title=title or "New Conversation", collection_id=collection_id)
            effective_collection_id = collection_id

        history_msgs = self.conversations.get_messages(conv.id)
        history = [{"role": m.role, "content": m.content} for m in history_msgs]

        result = self.pipeline.answer(
            question=question,
            history=history,
            collection_id=effective_collection_id,
            **rag_kwargs,
        )

        self.conversations.add_message(
            conversation_id=conv.id,
            role="user",
            content=question.strip(),
        )
        assistant_msg = self.conversations.add_message(
            conversation_id=conv.id,
            role="assistant",
            content=result.answer,
            rewritten_query=result.rewritten_query,
            citations_json=[c.to_dict() for c in result.citations],
            retrieved_chunks_json=[c.to_dict() for c in result.retrieved_chunks],
            retrieval_strategy=result.strategy,
            latency_ms=result.total_latency_ms,
            token_usage_json=result.token_usage,
        )
        self.activities.log(
            "chat_turn",
            f"Answered question in conversation '{conv.title}' using '{result.strategy}'.",
            {"conversation_id": conv.id, "strategy": result.strategy},
        )
        return ConversationalTurnResult(
            conversation_id=conv.id,
            message_id=assistant_msg.id,
            rag_result=result,
        )
