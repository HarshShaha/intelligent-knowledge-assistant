# System Architecture

## High-Level Component Architecture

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
        R_CHAT["/api/chat & /conversations"]
        R_EVAL["/api/evaluation"]
        R_HEALTH["/api/health & /settings"]
    end

    subgraph CORE["Core RAG Services"]
        ING["Ingestion Pipeline\n(Validate -> Hash -> Extract -> Clean -> Chunk)"]
        EMB["Embedding Engine\n(SentenceTransformers)"]
        RET["Retrieval Engine\n(Dense / BM25 / Hybrid / RRF / MMR / Cross-Encoder)"]
        RAG["RAG & Conversational Pipeline\n(Query Rewrite -> Prompt Guard -> LLM -> Citations)"]
        EVAL["Evaluation Runner\n(IR Metrics + RAGAS + Latency/Cost)"]
    end

    subgraph DATA["Persistence & Providers"]
        PG[("PostgreSQL + pgvector\n(Collections, Docs, Chunks, HNSW, History, Evals)")]
        FAISS[("FAISS Store\n(Experimental Benchmark Backend)")]
        LLM["LLM Provider\n(OpenAI / Ollama / OpenAI-Compatible)"]
    end

    UI -->|HTTP/JSON| API
    R_DOC --> ING
    ING --> EMB
    EMB --> PG
    R_CHAT --> RAG
    RAG --> RET
    RET --> PG
    RET --> FAISS
    RAG --> LLM
    R_EVAL --> EVAL
    EVAL --> RET
    EVAL --> RAG
    EVAL --> PG
```

## RAG Request & Grounding Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant CONV as Conversation Manager
    participant RET as Retrieval Engine
    participant LLM as LLM Provider
    participant DB as PostgreSQL + pgvector

    U->>API: POST /api/chat (question, collection_id, strategy)
    API->>DB: Load conversation history (if conversation_id)
    API->>CONV: Rewrite context-dependent query
    CONV-->>API: Standalone search query
    API->>RET: Retrieve chunks (Dense / BM25 / Hybrid / RRF / MMR)
    RET->>DB: Vector & metadata query
    DB-->>RET: Candidate chunks
    RET->>RET: Optional Cross-Encoder Reranking
    RET-->>API: Top-N grounded chunks + scores
    API->>LLM: Prompt (System Rules + Untrusted Context Block + Query)
    LLM-->>API: Grounded answer + usage metrics
    API->>API: Validate citations & attach source passages
    API->>DB: Persist conversation turn
    API-->>U: Answer, citations, retrieved chunks, latency
```
