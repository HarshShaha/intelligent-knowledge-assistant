# Project Roadmap

## Phase 1: Project Setup
- [x] Workspace and environment inspection
- [x] `.gitignore`, `.env.example`, `LICENSE`, `pyproject.toml`, `requirements.txt`
- [x] Architecture diagram (`docs/architecture.md`), `DEVELOPMENT_LOG.md`, `ROADMAP.md`
- [x] Local Git initialization and Python `.venv` dependencies installed
- [x] GitHub public repository creation and push

## Phase 2: Core RAG Implementation
- [x] Configuration, structured logging with secret redaction, domain exceptions
- [x] SQLAlchemy models, Alembic migrations, PostgreSQL + `pgvector` HNSW + SQLite fallback
- [x] Document ingestion pipeline (PDF, DOCX, TXT, MD + validation + hashing + chunking)
- [x] Embedding engine (`SentenceTransformers` with batching & dimension validation)
- [x] Dense retrieval + grounded generation + validated source citations

## Phase 3: Advanced Retrieval & Conversational RAG
- [x] BM25 lexical retrieval
- [x] Hybrid retrieval & Reciprocal Rank Fusion (RRF)
- [x] Maximum Marginal Relevance (MMR)
- [x] Cross-encoder reranking
- [x] Experimental FAISS backend
- [x] Conversational RAG, query rewriting, multi-query, contextual compression

## Phase 4: API & Frontend
- [x] FastAPI REST API + background ingestion + OpenAPI docs
- [x] Streamlit multi-page SaaS UI (7 pages connected to backend)

## Phase 5: Evaluation
- [x] Retrieval metrics (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`)
- [x] RAGAS integration (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`)
- [x] Experiment runner (Experiments 1–5) & Plotly comparison dashboard
- [x] Clearly labelled sample benchmark dataset (`data/sample_benchmark.json`)

## Phase 6: Production & Publication
- [x] Dockerfiles & `docker-compose.yml` (`pgvector/pgvector:pg16`, FastAPI, Streamlit)
- [x] Automated Pytest unit/API suite & PostgreSQL integration test
- [x] GitHub Actions CI workflow (with `pgvector` service container)
- [x] Complete `README.md` & documentation
- [x] Final GitHub repository push & verification
