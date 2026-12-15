"""Integration tests for PostgreSQL + pgvector HNSW similarity search.

Set TEST_POSTGRES_URL (e.g. postgresql+psycopg://user:pass@localhost:5432/db) to execute.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from app.db.init_db import init_database
from app.db.models import Base
from app.db.repositories import CollectionRepository
from app.db.session import create_db_engine
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.retrieval.base import RetrievalFilters
from app.retrieval.engine import RetrievalEngine
from tests.conftest import DeterministicTestEmbedder

TEST_POSTGRES_URL = os.getenv("TEST_POSTGRES_URL")


@pytest.mark.skipif(not TEST_POSTGRES_URL, reason="TEST_POSTGRES_URL not configured")
def test_postgres_pgvector_hnsw_roundtrip(tmp_path: Path) -> None:
    assert TEST_POSTGRES_URL is not None
    engine = create_db_engine(TEST_POSTGRES_URL)
    init_database(engine)

    with engine.connect() as conn:
        ext = conn.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'")).scalar()
        assert ext == "vector"

    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = SessionLocal()
    try:
        col = CollectionRepository(db).create("PG Integration Col")
        embedder = DeterministicTestEmbedder()
        pipeline = DocumentIngestionPipeline(db, embedder=embedder)
        doc = pipeline.ingest_sync(
            filename="pg_test.txt",
            content=b"PostgreSQL pgvector HNSW index accelerates high-dimensional cosine search.",
            collection_id=col.id,
        )
        assert doc.status == "indexed"

        ret = RetrievalEngine(db, embedder=embedder).retrieve(
            "HNSW cosine search",
            strategy="dense",
            top_k=3,
            similarity_threshold=0.0,
            filters=RetrievalFilters(collection_id=col.id),
        )
        assert ret.backend == "pgvector"
        assert len(ret.chunks) == 1
        assert ret.chunks[0].filename == "pg_test.txt"
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
