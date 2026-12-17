# Intelligent Knowledge Assistant

An end-to-end, production-oriented **Retrieval-Augmented Generation (RAG)** platform that allows users to upload, organize, search, and interact with multi-format document collections through grounded natural-language conversations, verifiable source citations, and quantitative retrieval/generation evaluation.

---

## 1. Project Overview

**Intelligent Knowledge Assistant** combines modular document ingestion, SentenceTransformer embeddings, PostgreSQL `pgvector` HNSW vector search, multi-strategy retrieval (Dense, BM25, Hybrid, Reciprocal Rank Fusion, MMR, and Cross-Encoder reranking), prompt-injection-hardened LLM generation, and an automated RAG evaluation suite behind a FastAPI REST backend and a 7-page Streamlit SaaS interface.

## 2. Problem Statement

Large Language Models are limited by static training cutoffs, lack visibility into private knowledge bases, and can hallucinate plausible-sounding but unverified claims. Production RAG systems solve this by grounding generation in retrieved organizational documents, while rigorous retrieval and generation evaluation ensures teams can measure and compare retrieval configurations objectively rather than guessing.

## 3. Key Features

- **Document Management & Collection Isolation**: Multi-file upload (`PDF`, `DOCX`, `TXT`, `MD`), collection CRUD, SHA-256 duplicate detection, filename sanitization, upload size enforcement, and asynchronous background ingestion.
- **Configurable Ingestion Pipeline**: 9-stage pipeline with page-number preservation (`PyMuPDF` / `python-docx`), text cleaning, and extensible chunking strategies (`fixed`, `recursive`, `sentence`) with configurable chunk size and overlap.
- **Vector Storage**: PostgreSQL + `pgvector` with HNSW cosine indexing (`alembic` migrations), plus an experimental `FAISS` (`IndexFlatIP`) backend for benchmarking against database vector search, and SQLite local fallback for zero-dependency quickstarts.
- **Modular Retrieval Engine**:
  - Dense semantic retrieval
  - BM25 lexical retrieval (`rank_bm25`)
  - Weighted Hybrid retrieval
  - Reciprocal Rank Fusion (`RRF`)
  - Maximum Marginal Relevance (`MMR`)
  - Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Grounded Conversational RAG**: Anti-prompt-injection `<retrieved_context>` isolation, verifiable `[Source N]` filename/page citations, explicit insufficient-evidence responses, token budget enforcement, and history-aware query rewriting / multi-query expansion / extractive contextual compression.
- **Evaluation & Benchmark Dashboard**: IR metrics (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`), RAGAS quality metrics (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`), latency/token/cost tracking, and interactive Plotly experiment comparison charts.
- **OpenAI-Compatible LLM Abstraction**: Supports OpenAI API, local Ollama (`/v1`), or any OpenAI-compatible server without hardcoding credentials.

## 4. Architecture Diagram

```mermaid
flowchart TB
    subgraph UI["Frontend Layer (Streamlit)"]
        ST_DASH["Dashboard"]
        ST_LIB["Document Library"]
        ST_CHAT["AI Chat"]
        ST_INSP["Retrieval Inspector"]
        ST_EVAL["Evaluation Dashboard"]
        ST_SET["Settings & About"]
    end

    subgraph API["API Layer (FastAPI)"]
        R_DOC["/api/documents"]
        R_COL["/api/collections"]
        R_CHAT["/api/chat & /api/retrieve"]
        R_EVAL["/api/evaluation"]
        R_HEALTH["/api/health & /api/settings"]
    end

    subgraph CORE["Core RAG Services"]
        ING["Ingestion Pipeline"]
        EMB["Embedding Engine"]
        RET["Retrieval Engine"]
        RAG["Grounded RAG & Conversation"]
        EVAL["Evaluation Runner"]
    end

    subgraph DATA["Persistence & Providers"]
        PG[("PostgreSQL + pgvector (HNSW)")]
        FAISS[("FAISS Experimental Store")]
        LLM["LLM Provider (OpenAI / Ollama)"]
    end

    UI -->|HTTP/JSON| API
    R_DOC --> ING --> EMB --> PG
    R_CHAT --> RAG --> RET
    RET --> PG
    RET --> FAISS
    RAG --> LLM
    R_EVAL --> EVAL --> RET
    EVAL --> RAG
    EVAL --> PG
```

Additional sequence diagrams are available in [docs/architecture.md](docs/architecture.md).

## 5. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python 3.11+ (Docker/CI: Python 3.12), Type Hints, Ruff |
| **Backend API** | FastAPI, Pydantic v2, Uvicorn |
| **Frontend UI** | Streamlit, Custom CSS, Plotly |
| **RAG & NLP** | LangChain (`langchain`, `langchain-text-splitters`, `langchain-openai`), `tiktoken` |
| **Document Parsing** | PyMuPDF (`fitz`), `python-docx`, UTF-8/fallback TXT & Markdown |
| **Embeddings & Reranking** | `sentence-transformers` (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) |
| **Vector & Relational DB** | PostgreSQL 16 + `pgvector` (HNSW), SQLAlchemy 2.0, Alembic, `faiss-cpu` (experimental) |
| **Evaluation** | RAGAS, scikit-learn, pandas, NumPy |
| **DevOps & Testing** | Docker, Docker Compose, Pytest, GitHub Actions |

## 6. RAG Pipeline Explanation

1. **Ingestion**: Uploaded files are validated (extension, size, filename sanitization), hashed (SHA-256 duplicate check), extracted with page metadata, cleaned, chunked (`recursive`, `fixed`, or `sentence`), embedded in batches, and persisted to `document_chunks`.
2. **Query Processing**: In multi-turn conversations, follow-up questions with coreferences are rewritten into standalone search queries while keeping collection boundaries locked.
3. **Retrieval & Reranking**: Candidate chunks are fetched via Dense, BM25, Hybrid, RRF, or MMR, optionally expanded via multi-query RRF, and optionally reordered by a Cross-Encoder.
4. **Grounded Generation**: Selected chunks within the configured token budget are placed inside `<retrieved_context>` delimiters with explicit anti-prompt-injection instructions. Citations (`[Source N]`) are validated against retrieved chunk indices so no citation can be fabricated.

## 7. Retrieval Techniques

- **Dense (`dense`)**: Cosine similarity search using `pgvector` HNSW (`vector_cosine_ops`) on PostgreSQL or normalized NumPy cosine similarity on SQLite.
- **Lexical (`bm25`)**: `BM25Okapi` scoring over tokenized chunks for exact identifiers, codes, and rare terms.
- **Weighted Hybrid (`hybrid`)**: Linear combination of normalized dense and BM25 scores.
- **Reciprocal Rank Fusion (`hybrid_rrf`)**: Combines ranked lists via $\sum \frac{1}{k + \text{rank}}$ ($k=60$).
- **Maximum Marginal Relevance (`mmr`)**: Balances query relevance against inter-chunk similarity to reduce duplicate passages.
- **Cross-Encoder Reranking (`hybrid_rerank`)**: Re-scores `(query, passage)` pairs jointly for high-precision top-$N$ selection.

## 8. Evaluation Methodology

- **Information Retrieval Metrics**: `Precision@K`, `Recall@K`, `MRR`, and `NDCG@K` computed against ground-truth document IDs or filenames. Missing ground truth yields `null` (`N/A`), never fake zero scores.
- **RAGAS Quality Metrics**: `Faithfulness`, `Answer Relevancy`, `Context Precision`, and `Context Recall` when an LLM provider is configured.
- **Operational Telemetry**: Retrieval latency, generation latency, total latency, token consumption, and estimated USD cost.
- **Preset Experiments**:
  1. `Experiment 1: Basic Dense RAG`
  2. `Experiment 2: BM25 RAG`
  3. `Experiment 3: Hybrid RAG`
  4. `Experiment 4: Hybrid RAG + Reranking`
  5. `Experiment 5: Advanced RAG` (RRF + Reranking + MMR + Multi-Query + Contextual Compression)

## 9. Project Directory Structure

```text
├── .github/workflows/ci.yml        # Ruff lint + Pytest + PostgreSQL pgvector CI
├── alembic/                        # Database schema migrations (pgvector + HNSW)
├── app/
│   ├── api/                        # FastAPI app, schemas, DI, REST routes
│   ├── core/                       # Settings, structured logging, exceptions
│   ├── db/                         # SQLAlchemy models, sessions, repositories
│   ├── embeddings/                 # BaseEmbedder & SentenceTransformerEmbedder
│   ├── evaluation/                 # IR metrics, RAGAS wrapper, experiment runner
│   ├── ingestion/                  # Validators, extractors, cleaners, chunkers, pipeline
│   ├── llm/                        # OpenAI/Ollama client, prompt guard, query rewriter
│   ├── rag/                        # Grounded RAG & conversational manager
│   ├── retrieval/                  # Dense, BM25, Hybrid, RRF, MMR, Reranker, FAISS
│   └── ui/                         # Streamlit app + 7 pages
├── data/sample_benchmark.json      # Clearly labelled example benchmark dataset
├── docs/architecture.md            # Mermaid architecture & sequence diagrams
├── scripts/init_db.py              # Database initialization CLI helper
├── tests/                          # Unit, API, and PostgreSQL integration tests
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## 10. Installation Instructions

```bash
git clone https://github.com/HarshShaha/intelligent-knowledge-assistant.git
cd intelligent-knowledge-assistant
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 11. Environment Configuration

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Key variables:
- `DATABASE_URL`: PostgreSQL `pgvector` URL (`postgresql+psycopg://...`) or `sqlite:///./data/ika_local.db` for local quickstarts without PostgreSQL.
- `LLM_PROVIDER`: `openai`, `ollama`, or `openai_compatible`.
- `LLM_API_KEY`: Your OpenAI (or compatible) API key. Leave blank if using local Ollama or running retrieval/ingestion only.
- `LLM_MODEL`: e.g. `gpt-4o-mini` (or `OLLAMA_MODEL=llama3.1`).

## 12. Docker Setup

Launch PostgreSQL (`pgvector/pgvector:pg16`), FastAPI backend (runs `alembic upgrade head` automatically), and Streamlit frontend:

```bash
cp .env.example .env
# Add your LLM_API_KEY in .env (or set LLM_PROVIDER=ollama, OLLAMA_MODEL=llama3.2,
# and OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 for host Ollama)
docker compose up --build
```

Services:
- **Streamlit UI**: `http://localhost:8501`
- **FastAPI Swagger Docs**: `http://localhost:8000/docs`
- **PostgreSQL + pgvector**: `localhost:5432`

## 13. Local Execution Instructions

1. Initialize the database:
   ```bash
   alembic upgrade head
   python -m scripts.init_db
   ```
2. Start the FastAPI backend:
   ```bash
   uvicorn app.api.main:app --reload --port 8000
   ```
3. Start the Streamlit frontend in a second terminal:
   ```bash
   streamlit run app/ui/main.py --server.port 8501
   ```
4. Run automated tests and linter:
   ```bash
   ruff check app tests scripts
   pytest -v
   ```

## 14. API Documentation

Interactive OpenAPI/Swagger documentation is available at `http://localhost:8000/docs`.

Core endpoints:
- `GET /api/health` — Database readiness, LLM config status, stats, recent activity
- `POST /api/collections`, `GET /api/collections`, `DELETE /api/collections/{collection_id}`
- `POST /api/documents/upload`, `GET /api/documents`, `GET /api/documents/{document_id}`, `DELETE /api/documents/{document_id}`
- `POST /api/chat` — Conversational grounded RAG with citations
- `POST /api/retrieve` — Retrieval Inspector (chunks + per-stage scores, no LLM call)
- `GET /api/conversations`, `GET /api/conversations/{conversation_id}`, `DELETE /api/conversations/{conversation_id}`
- `POST /api/evaluation/run`, `GET /api/evaluation/results`, `GET /api/evaluation/presets`, `GET /api/evaluation/sample-dataset`
- `GET /api/settings`, `PATCH /api/settings`

## 15. Example Queries

- *"What are the key stages of a Retrieval-Augmented Generation pipeline?"*
- *"How does Reciprocal Rank Fusion combine dense and BM25 rankings?"*
- Follow-up in same session: *"What are its main advantages over single-stage vector search?"*

## 16. Screenshots

See [docs/screenshots/README.md](docs/screenshots/README.md) for UI capture notes across the 7 Streamlit pages (`Dashboard`, `Document Library`, `AI Chat`, `Retrieval Inspector`, `Evaluation Dashboard`, `Settings`, `About`).

## 17. Benchmark Results

An example benchmark dataset is provided in [data/sample_benchmark.json](data/sample_benchmark.json) (explicitly labelled as sample schema data, not measured results). Use the **Evaluation Dashboard** or `POST /api/evaluation/run` against your indexed document collection to generate reproducible retrieval (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`) and RAGAS quality metrics.

- **Automated Verification**: `26 passed, 1 skipped` in unit & FastAPI integration suite (`tests/integration/test_postgres_pgvector.py` executes against live `pgvector/pgvector:pg16` when `TEST_POSTGRES_URL` is set, such as in GitHub Actions CI).

## 18. Limitations

- **Scanned PDFs**: PyMuPDF extracts embedded text; image-only scanned PDFs without an OCR text layer return a clear extraction error rather than running OCR.
- **Single-Tenant Default**: Initial release targets single-user/local deployments without authentication middleware (repository/service layers are structured for tenant/user isolation later).
- **RAGAS Cost/Latency**: Full RAGAS evaluation makes LLM judge calls and requires a configured `LLM_API_KEY` or local Ollama model.

## 19. Future Improvements

- OCR fallback (`tesseract` / vision parser) for scanned PDFs.
- Streaming SSE responses in `/api/chat` and Streamlit chat UI.
- JWT/OAuth2 user authentication and per-user collection isolation.
- Persistent on-disk HNSW/FAISS hybrid index synchronization for large corpora.

## 20. License

MIT License — see [LICENSE](LICENSE).
