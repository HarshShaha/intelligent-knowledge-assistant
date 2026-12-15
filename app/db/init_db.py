"""Database initialization, pgvector extension bootstrap, and HNSW index setup."""

from __future__ import annotations

from sqlalchemy import Engine, text

from app.core.logging import get_logger
from app.db.models import Base, Collection
from app.db.session import get_engine, get_session_factory

logger = get_logger(__name__)

DEFAULT_COLLECTION_NAME = "General Knowledge"


def init_database(engine: Engine | None = None) -> None:
    """Initialize database extension, schema tables, HNSW index, and default collection."""
    target_engine = engine or get_engine()
    is_postgres = target_engine.dialect.name == "postgresql"

    if is_postgres:
        with target_engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        logger.info("Ensured pgvector extension is enabled.")

    Base.metadata.create_all(bind=target_engine)

    if is_postgres:
        with target_engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw "
                    "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )
        logger.info("Ensured HNSW vector index on document_chunks.embedding.")

    session_factory = get_session_factory() if engine is None else None
    if session_factory is not None:
        with session_factory() as db:
            existing = db.query(Collection).filter(Collection.name == DEFAULT_COLLECTION_NAME).first()
            if existing is None:
                db.add(
                    Collection(
                        name=DEFAULT_COLLECTION_NAME,
                        description="Default collection for general uploaded documents.",
                    )
                )
                db.commit()
                logger.info("Created default collection '%s'.", DEFAULT_COLLECTION_NAME)
