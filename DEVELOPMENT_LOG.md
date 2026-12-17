# Development Log

## Phase 1–6 Implementation Summary
- **Date**: 2026-12-15
- **Completed**:
  - **Phase 1**: Project structure, `.gitignore`, `.env.example`, `LICENSE`, `pyproject.toml`, `requirements.txt`, `docs/architecture.md`, local Git initialization (`main`), Python `.venv` with all dependencies installed.
  - **Phase 2**: Core config & secret-redacting logging, SQLAlchemy ORM models (`Collection`, `Document`, `DocumentChunk`, `Conversation`, `Message`, `EvaluationRun`, `ActivityLog`), Alembic migration `0001_initial_schema` with `pgvector` HNSW index, 9-stage ingestion pipeline (`PyMuPDF`, `python-docx`, TXT, MD, SHA-256 deduplication, `fixed`/`recursive`/`sentence` chunkers), SentenceTransformer embedder.
  - **Phase 3**: Retrieval Engine (`Dense`, `BM25` with small-corpus positive IDF floor fix, `Hybrid`, `RRF`, `MMR`, `CrossEncoderReranker`, experimental `FaissExperimentalStore`), OpenAI/Ollama LLM abstraction with explicit missing-key errors, prompt-injection isolation, citation validation, query rewriting, multi-query expansion, and extractive contextual compression.
  - **Phase 4**: FastAPI backend (`/api/health`, `/api/collections`, `/api/documents`, `/api/chat`, `/api/retrieve`, `/api/conversations`, `/api/evaluation`, `/api/settings`) and 7-page Streamlit SaaS frontend.
  - **Phase 5**: Retrieval IR metrics (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`), RAGAS integration, preset experiment runner (`Experiments 1–5`), Plotly comparison charts, and clearly labelled `data/sample_benchmark.json`.
  - **Phase 6**: `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml` (`pgvector/pgvector:pg16`), GitHub Actions CI (`.github/workflows/ci.yml`), and comprehensive Pytest suite (`26 passed`, `1 skipped` awaiting PostgreSQL URL).
- **Verified Bugs Fixed During Testing**:
  - Fixed FastAPI 204 DELETE route return annotations (`Response(status_code=204)`) that failed Starlette body assertion.
  - Fixed `BM25Okapi` zero-IDF edge case on 1–2 chunk corpora by clamping positive IDF floor (`max(idf, 0.1)`).
- **Docker & Local Verification**:
  - Installed WSL2 (`3.0.5.0`) and Docker Desktop (`4.102.0`) locally and executed `docker compose up --build`.
  - Verified `ika_postgres` (`pgvector/pgvector:pg16`), `ika_backend` (`rag-backend`), and `ika_frontend` (`rag-frontend`) reached `(healthy)` status on ports `5432`, `8000`, and `8501`.
  - Fixed Streamlit `app.py` module shadowing & auto-discovered `pages/` directory by moving entrypoint to `app/ui/main.py` and views to `app/ui/views/` (verified live via `streamlit.testing.v1.AppTest` inside `ika_frontend`).
  - Verified live `/api/health` (`postgresql+pgvector`), Streamlit `/_stcore/health` (`ok`), document ingestion with `sentence-transformers/all-MiniLM-L6-v2`, `/api/retrieve` (`hybrid_rrf` against `pgvector`), and end-to-end `/api/chat` with local Ollama (`llama3.2`) returning grounded `[Source N]` citations.
- **Next / Remaining**:
  - Public GitHub repository (`HarshShaha/intelligent-knowledge-assistant`) synchronized with GitHub Actions CI (`pgvector/pgvector:pg16` integration + Pytest).
