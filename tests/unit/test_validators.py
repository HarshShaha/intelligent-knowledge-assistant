"""Tests for file validation, sanitization, and duplicate hash detection."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from app.core.exceptions import DuplicateDocumentError, ValidationError
from app.db.repositories import CollectionRepository
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.ingestion.validators import (
    compute_sha256,
    sanitize_filename,
    validate_file_extension,
    validate_file_size,
)


def test_filename_sanitization_blocks_traversal() -> None:
    safe = sanitize_filename("../../etc/passwd;rm -rf.pdf")
    assert "/" not in safe and "\\" not in safe and ".." not in safe
    assert safe.endswith(".pdf")


def test_invalid_extension_and_size_rejected() -> None:
    with pytest.raises(ValidationError):
        validate_file_extension("malware.exe")
    with pytest.raises(ValidationError):
        validate_file_size(b"", 1024)
    with pytest.raises(ValidationError):
        validate_file_size(b"x" * 2048, 1024)


def test_duplicate_hash_detection_in_pipeline(db_session: Session, test_embedder) -> None:
    col = CollectionRepository(db_session).get_by_name("General Knowledge")
    assert col is not None
    pipeline = DocumentIngestionPipeline(db_session, embedder=test_embedder)
    content = b"Unique technical knowledge about HNSW vector search."
    assert len(compute_sha256(content)) == 64

    doc = pipeline.ingest_sync(filename="hnsw.txt", content=content, collection_id=col.id)
    assert doc.status == "indexed"
    assert doc.chunk_count >= 1

    with pytest.raises(DuplicateDocumentError):
        pipeline.ingest_sync(filename="hnsw_copy.txt", content=content, collection_id=col.id)
