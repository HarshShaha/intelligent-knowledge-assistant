"""Tests for experimental FAISS vector store."""

from __future__ import annotations

from app.retrieval.base import RetrievalFilters
from app.retrieval.faiss_store import FaissExperimentalStore


def test_faiss_build_and_filtered_search(test_embedder) -> None:
    texts = [
        ("c1", "d1", "col-a", "rag.pdf", "pdf", "Retrieval augmented generation uses vector indexes."),
        ("c2", "d2", "col-b", "notes.txt", "txt", "Docker Compose orchestrates Postgres and FastAPI."),
    ]
    vecs = test_embedder.embed_documents([t[5] for t in texts])
    payload = [
        {
            "chunk_id": cid,
            "document_id": did,
            "collection_id": col_id,
            "filename": fname,
            "file_type": ftype,
            "page_number": 1,
            "chunk_index": 0,
            "content": content,
            "embedding": vec,
        }
        for (cid, did, col_id, fname, ftype, content), vec in zip(texts, vecs, strict=True)
    ]

    store = FaissExperimentalStore(dimension=384)
    build_ms = store.build_from_chunks(payload)
    assert build_ms >= 0.0
    assert store.size == 2

    q_vec = test_embedder.embed_query("Docker Postgres FastAPI")
    res = store.search(q_vec, top_k=2, filters=RetrievalFilters(collection_id="col-b"))
    assert len(res) == 1
    assert res[0].chunk_id == "c2"
