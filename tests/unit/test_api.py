"""FastAPI endpoint integration tests using TestClient and offline mocks."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_full_api_workflow(api_client: TestClient) -> None:
    # 1. Health check
    health = api_client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    # 2. Create collection
    col_resp = api_client.post(
        "/api/collections",
        json={"name": "API Docs", "description": "Collection for API testing"},
    )
    assert col_resp.status_code == 201
    collection_id = col_resp.json()["id"]

    # 3. Upload document (synchronous mode)
    up_resp = api_client.post(
        "/api/documents/upload",
        files=[("files", ("architecture.md", b"FastAPI serves REST endpoints backed by pgvector.", "text/markdown"))],
        data={"collection_id": collection_id, "chunk_strategy": "recursive", "process_sync": "true"},
    )
    assert up_resp.status_code == 202
    doc_id = up_resp.json()["uploaded"][0]["id"]
    assert up_resp.json()["uploaded"][0]["status"] == "indexed"

    # 4. List and inspect document
    docs_resp = api_client.get("/api/documents", params={"collection_id": collection_id})
    assert docs_resp.status_code == 200
    assert len(docs_resp.json()) == 1

    # 5. Retrieval inspector
    ret_resp = api_client.post(
        "/api/retrieve",
        json={"query": "pgvector FastAPI", "collection_id": collection_id, "strategy": "hybrid_rrf", "top_k": 3},
    )
    assert ret_resp.status_code == 200
    assert len(ret_resp.json()["chunks"]) == 1

    # 6. Chat & conversation management
    chat_resp = api_client.post(
        "/api/chat",
        json={"question": "What backs FastAPI?", "collection_id": collection_id, "strategy": "dense", "similarity_threshold": 0.0},
    )
    assert chat_resp.status_code == 200
    conv_id = chat_resp.json()["conversation_id"]
    assert len(chat_resp.json()["citations"]) == 1

    convs = api_client.get("/api/conversations")
    assert convs.status_code == 200
    assert any(c["id"] == conv_id for c in convs.json())

    # 7. Evaluation endpoint
    eval_resp = api_client.post(
        "/api/evaluation/run",
        json={
            "experiment_name": "API Benchmark",
            "collection_id": collection_id,
            "strategy": "dense",
            "run_generation": True,
            "run_ragas": False,
            "samples": [
                {
                    "question": "What backs FastAPI?",
                    "expected_answer": "pgvector",
                    "relevant_filenames": ["architecture.md"],
                }
            ],
        },
    )
    assert eval_resp.status_code == 201
    assert eval_resp.json()["retrieval_metrics_json"]["recall_at_k"] == 1.0

    # 8. Cleanup document, conversation, collection
    assert api_client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert api_client.delete(f"/api/conversations/{conv_id}").status_code == 204
    assert api_client.delete(f"/api/collections/{collection_id}").status_code == 204


def test_api_validation_rejects_bad_inputs(api_client: TestClient) -> None:
    bad_chat = api_client.post("/api/chat", json={"question": ""})
    assert bad_chat.status_code == 422

    bad_settings = api_client.patch(
        "/api/settings",
        json={"default_chunk_size": 200, "default_chunk_overlap": 300},
    )
    assert bad_settings.status_code == 400
