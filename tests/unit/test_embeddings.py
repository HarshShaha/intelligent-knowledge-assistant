"""Tests for embedding generation and error handling."""

from __future__ import annotations

import pytest

from app.core.exceptions import EmbeddingError
from app.embeddings.sentence_transformer import SentenceTransformerEmbedder


def test_deterministic_embedder_dimensions_and_batching(test_embedder) -> None:
    vecs = test_embedder.embed_documents(["alpha beta", "gamma delta"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    q_vec = test_embedder.embed_query("alpha beta")
    assert len(q_vec) == 384
    assert vecs[0] == q_vec


def test_sentence_transformer_rejects_empty_query() -> None:
    embedder = SentenceTransformerEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    with pytest.raises(EmbeddingError):
        embedder.embed_query("   ")
