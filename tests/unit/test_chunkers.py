"""Tests for chunking strategies and chunk metadata preservation."""

from __future__ import annotations

import pytest

from app.core.exceptions import ValidationError
from app.ingestion.chunkers import get_chunker
from app.ingestion.extractors import ExtractedPage


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_chunk_generation_and_metadata_preservation(strategy: str) -> None:
    pages = [
        ExtractedPage(
            text=(
                "Retrieval-Augmented Generation grounds LLM answers in external documents. "
                "Dense embeddings capture semantic similarity across paraphrases. "
                "BM25 provides exact lexical keyword matching for rare identifiers. "
                "Reciprocal Rank Fusion combines both rankings effectively."
            ),
            page_number=3,
        )
    ]
    chunker = get_chunker(strategy=strategy, chunk_size=120, chunk_overlap=20)
    chunks = chunker.chunk_pages(
        pages,
        base_metadata={"document_id": "doc-123", "collection_id": "col-1", "filename": "rag.pdf"},
    )
    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.page_number == 3
        assert chunk.token_count > 0
        assert chunk.metadata["document_id"] == "doc-123"
        assert chunk.metadata["collection_id"] == "col-1"
        assert chunk.metadata["filename"] == "rag.pdf"
        assert chunk.metadata["chunk_strategy"] == strategy


def test_invalid_chunk_overlap_rejected() -> None:
    with pytest.raises(ValidationError):
        get_chunker(strategy="recursive", chunk_size=100, chunk_overlap=100)
