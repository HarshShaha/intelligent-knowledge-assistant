"""HTTP client connecting the Streamlit UI to the FastAPI backend."""

from __future__ import annotations

from typing import Any

import httpx

from app.core.config import get_settings


class BackendClient:
    """Thin synchronous REST client for FastAPI endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 120.0) -> None:
        self.base_url = (base_url or get_settings().backend_url).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.request(method, url, **kwargs)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"API error ({resp.status_code}): {detail}")
        if resp.status_code == 204 or not resp.content:
            return None
        return resp.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/health")

    def list_collections(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/collections")

    def create_collection(self, name: str, description: str | None = None) -> dict[str, Any]:
        return self._request("POST", "/api/collections", json={"name": name, "description": description})

    def delete_collection(self, collection_id: str) -> None:
        self._request("DELETE", f"/api/collections/{collection_id}")

    def list_documents(self, collection_id: str | None = None, search: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, str] = {}
        if collection_id:
            params["collection_id"] = collection_id
        if search:
            params["search"] = search
        return self._request("GET", "/api/documents", params=params)

    def upload_documents(
        self,
        *,
        files: list[tuple[str, bytes, str]],
        collection_id: str,
        chunk_strategy: str,
        chunk_size: int,
        chunk_overlap: int,
        process_sync: bool = True,
    ) -> dict[str, Any]:
        multipart = [("files", (name, data, mime)) for name, data, mime in files]
        form_data = {
            "collection_id": collection_id,
            "chunk_strategy": chunk_strategy,
            "chunk_size": str(chunk_size),
            "chunk_overlap": str(chunk_overlap),
            "process_sync": "true" if process_sync else "false",
        }
        return self._request("POST", "/api/documents/upload", files=multipart, data=form_data)

    def delete_document(self, document_id: str) -> None:
        self._request("DELETE", f"/api/documents/{document_id}")

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/chat", json=payload)

    def retrieve_inspect(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/retrieve", json=payload)

    def list_conversations(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/conversations")

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/conversations/{conversation_id}")

    def delete_conversation(self, conversation_id: str) -> None:
        self._request("DELETE", f"/api/conversations/{conversation_id}")

    def get_eval_presets(self) -> dict[str, Any]:
        return self._request("GET", "/api/evaluation/presets")

    def get_sample_dataset(self) -> dict[str, Any]:
        return self._request("GET", "/api/evaluation/sample-dataset")

    def run_evaluation(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/evaluation/run", json=payload)

    def list_evaluations(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/evaluation/results")

    def get_settings(self) -> dict[str, Any]:
        return self._request("GET", "/api/settings")

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("PATCH", "/api/settings", json=payload)
