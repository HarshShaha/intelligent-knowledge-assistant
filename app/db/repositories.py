"""Repository classes encapsulating all SQLAlchemy database operations."""

from __future__ import annotations

from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.models import (
    ActivityLog,
    Collection,
    Conversation,
    Document,
    DocumentChunk,
    EvaluationRun,
    Message,
)


class CollectionRepository:
    """Data access for document collections."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, name: str, description: str | None = None) -> Collection:
        collection = Collection(name=name.strip(), description=description)
        self.db.add(collection)
        self.db.commit()
        self.db.refresh(collection)
        return collection

    def get(self, collection_id: str) -> Collection | None:
        return self.db.get(Collection, collection_id)

    def get_by_name(self, name: str) -> Collection | None:
        stmt = select(Collection).where(Collection.name == name.strip())
        return self.db.scalar(stmt)

    def list_all(self) -> list[dict[str, Any]]:
        stmt = (
            select(
                Collection,
                func.count(Document.id).label("document_count"),
            )
            .outerjoin(Document, Collection.id == Document.collection_id)
            .group_by(Collection.id)
            .order_by(Collection.created_at.asc())
        )
        rows = self.db.execute(stmt).all()
        return [
            {
                "id": col.id,
                "name": col.name,
                "description": col.description,
                "document_count": int(doc_count),
                "created_at": col.created_at,
            }
            for col, doc_count in rows
        ]

    def delete(self, collection_id: str) -> None:
        collection = self.get(collection_id)
        if collection is None:
            raise NotFoundError(f"Collection '{collection_id}' not found.")
        self.db.delete(collection)
        self.db.commit()


class DocumentRepository:
    """Data access for uploaded documents and their chunks."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def find_duplicate(self, collection_id: str, file_hash: str) -> Document | None:
        stmt = select(Document).where(
            Document.collection_id == collection_id,
            Document.file_hash == file_hash,
        )
        return self.db.scalar(stmt)

    def create(self, **kwargs: Any) -> Document:
        doc = Document(**kwargs)
        self.db.add(doc)
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def get(self, document_id: str) -> Document | None:
        return self.db.get(Document, document_id)

    def list_documents(
        self,
        collection_id: str | None = None,
        search: str | None = None,
    ) -> list[Document]:
        stmt = select(Document).order_by(desc(Document.created_at))
        if collection_id:
            stmt = stmt.where(Document.collection_id == collection_id)
        if search:
            stmt = stmt.where(Document.filename.ilike(f"%{search.strip()}%"))
        return list(self.db.scalars(stmt).all())

    def update_status(
        self,
        document_id: str,
        status: str,
        *,
        page_count: int | None = None,
        chunk_count: int | None = None,
        error_message: str | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> Document:
        doc = self.get(document_id)
        if doc is None:
            raise NotFoundError(f"Document '{document_id}' not found.")
        doc.status = status
        if page_count is not None:
            doc.page_count = page_count
        if chunk_count is not None:
            doc.chunk_count = chunk_count
        if error_message is not None:
            doc.error_message = error_message
        if metadata_json is not None:
            doc.metadata_json = metadata_json
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        self.db.add_all(chunks)
        self.db.commit()

    def get_chunks(
        self,
        collection_id: str | None = None,
        document_id: str | None = None,
        file_type: str | None = None,
    ) -> list[DocumentChunk]:
        stmt = select(DocumentChunk).join(Document, DocumentChunk.document_id == Document.id)
        if collection_id:
            stmt = stmt.where(DocumentChunk.collection_id == collection_id)
        if document_id:
            stmt = stmt.where(DocumentChunk.document_id == document_id)
        if file_type:
            stmt = stmt.where(Document.file_type == file_type.lower())
        stmt = stmt.order_by(DocumentChunk.document_id, DocumentChunk.chunk_index)
        return list(self.db.scalars(stmt).all())

    def delete(self, document_id: str) -> Document:
        doc = self.get(document_id)
        if doc is None:
            raise NotFoundError(f"Document '{document_id}' not found.")
        self.db.delete(doc)
        self.db.commit()
        return doc


class ConversationRepository:
    """Data access for conversations and chat turns."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, title: str = "New Conversation", collection_id: str | None = None) -> Conversation:
        conv = Conversation(title=title, collection_id=collection_id)
        self.db.add(conv)
        self.db.commit()
        self.db.refresh(conv)
        return conv

    def get(self, conversation_id: str) -> Conversation | None:
        return self.db.get(Conversation, conversation_id)

    def list_all(self) -> list[Conversation]:
        stmt = select(Conversation).order_by(desc(Conversation.updated_at))
        return list(self.db.scalars(stmt).all())

    def add_message(self, **kwargs: Any) -> Message:
        msg = Message(**kwargs)
        self.db.add(msg)
        self.db.commit()
        self.db.refresh(msg)
        return msg

    def get_messages(self, conversation_id: str) -> list[Message]:
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc())
        )
        return list(self.db.scalars(stmt).all())

    def delete(self, conversation_id: str) -> None:
        conv = self.get(conversation_id)
        if conv is None:
            raise NotFoundError(f"Conversation '{conversation_id}' not found.")
        self.db.delete(conv)
        self.db.commit()


class EvaluationRepository:
    """Data access for RAG evaluation experiments."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, **kwargs: Any) -> EvaluationRun:
        run = EvaluationRun(**kwargs)
        self.db.add(run)
        self.db.commit()
        self.db.refresh(run)
        return run

    def list_all(self) -> list[EvaluationRun]:
        stmt = select(EvaluationRun).order_by(desc(EvaluationRun.created_at))
        return list(self.db.scalars(stmt).all())

    def get(self, run_id: str) -> EvaluationRun | None:
        return self.db.get(EvaluationRun, run_id)


class ActivityRepository:
    """Data access for dashboard stats and recent activity."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def log(self, event_type: str, description: str, metadata: dict[str, Any] | None = None) -> None:
        entry = ActivityLog(
            event_type=event_type,
            description=description,
            metadata_json=metadata or {},
        )
        self.db.add(entry)
        self.db.commit()

    def recent(self, limit: int = 15) -> list[ActivityLog]:
        stmt = select(ActivityLog).order_by(desc(ActivityLog.created_at)).limit(limit)
        return list(self.db.scalars(stmt).all())

    def stats(self) -> dict[str, int]:
        return {
            "total_documents": int(self.db.scalar(select(func.count(Document.id))) or 0),
            "total_collections": int(self.db.scalar(select(func.count(Collection.id))) or 0),
            "total_chunks": int(self.db.scalar(select(func.count(DocumentChunk.id))) or 0),
            "total_conversations": int(self.db.scalar(select(func.count(Conversation.id))) or 0),
            "total_evaluations": int(self.db.scalar(select(func.count(EvaluationRun.id))) or 0),
        }
