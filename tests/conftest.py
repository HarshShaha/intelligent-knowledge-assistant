"""Pytest fixtures providing isolated SQLite DB, deterministic offline embedder, and mock LLM."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.api.dependencies import (
    get_embedding_engine,
    get_optional_llm_client,
    get_retrieval_engine,
)
from app.api.main import create_app
from app.core.config import get_settings
from app.db.init_db import init_database
from app.db.models import Base
from app.db.repositories import CollectionRepository
from app.db.session import create_db_engine, get_db, reset_engine
from app.embeddings.base import BaseEmbedder
from app.llm.base import BaseLLMClient, LLMResponse
from app.retrieval.engine import RetrievalEngine
from app.retrieval.reranker import CrossEncoderReranker


class DeterministicTestEmbedder(BaseEmbedder):
    """Offline deterministic 384-d bag-of-n-gram hash embedder for unit/API tests."""

    model_name = "test/deterministic-384"
    dimension = 384

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        words = [w.lower().strip(".,!?;:\"'()") for w in text.split() if w.strip()]
        if not words:
            vec[0] = 1.0
            return vec
        for word in words:
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM mock returning grounded [Source 1] answers."""

    provider = "mock"
    model = "mock-rag-model"

    def __init__(self, response_text: str | None = None) -> None:
        self.response_text = response_text
        self.calls: list[dict[str, str]] = []

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        content = self.response_text or (
            "Based on the retrieved documents, this behavior is explicitly documented [Source 1]."
        )
        return LLMResponse(
            content=content,
            model=self.model,
            provider=self.provider,
            prompt_tokens=120,
            completion_tokens=24,
            total_tokens=144,
            latency_ms=12.5,
            estimated_cost_usd=0.0001,
        )


@pytest.fixture()
def test_embedder() -> DeterministicTestEmbedder:
    return DeterministicTestEmbedder()


@pytest.fixture()
def mock_llm() -> MockLLMClient:
    return MockLLMClient()


@pytest.fixture()
def test_reranker() -> CrossEncoderReranker:
    def _lexical_scorer(pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for q, doc in pairs:
            q_words = set(q.lower().split())
            d_words = set(doc.lower().split())
            scores.append(float(len(q_words & d_words)) + 0.1)
        return scores

    return CrossEncoderReranker(model_name="test-cross-encoder", scorer=_lexical_scorer)


@pytest.fixture()
def db_session(tmp_path: Path) -> Session:
    db_path = tmp_path / "test_ika.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    init_database(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = SessionLocal()
    col_repo = CollectionRepository(session)
    if col_repo.get_by_name("General Knowledge") is None:
        col_repo.create("General Knowledge", "Default test collection")
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture()
def api_client(
    tmp_path: Path,
    db_session: Session,
    test_embedder: DeterministicTestEmbedder,
    mock_llm: MockLLMClient,
    test_reranker: CrossEncoderReranker,
) -> TestClient:
    settings = get_settings()
    orig_db_url = settings.database_url
    orig_upload_dir = settings.upload_dir
    settings.database_url = f"sqlite:///{tmp_path / 'lifespan_test.db'}"
    settings.upload_dir = tmp_path / "uploads"
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    reset_engine()

    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_embedding_engine] = lambda: test_embedder
    app.dependency_overrides[get_retrieval_engine] = lambda: RetrievalEngine(
        db_session, embedder=test_embedder, reranker=test_reranker
    )
    app.dependency_overrides[get_optional_llm_client] = lambda: mock_llm

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        reset_engine()
        settings.database_url = orig_db_url
        settings.upload_dir = orig_upload_dir
