"""About page displaying architecture, stack, version, and developer metadata."""

from __future__ import annotations

import streamlit as st

from app.ui.api_client import BackendClient


def render(client: BackendClient) -> None:
    st.title("About Intelligent Knowledge Assistant")

    try:
        cfg = client.get_settings()
    except Exception:
        cfg = {}

    st.markdown(
        """
**Intelligent Knowledge Assistant** is an end-to-end Retrieval-Augmented Generation (RAG) platform
built for production-oriented document search, grounded question answering, source verification,
and quantitative retrieval/generation benchmarking.
"""
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Core Capabilities")
        st.markdown(
            """
- **Ingestion**: PDF (PyMuPDF), DOCX (`python-docx`), TXT, Markdown with SHA-256 deduplication and page preservation.
- **Chunking**: Fixed, Recursive Character, and Sentence-aware splitters.
- **Vector Storage**: PostgreSQL + `pgvector` (HNSW index) via SQLAlchemy & Alembic, plus experimental FAISS comparison.
- **Retrieval**: Dense, BM25, Hybrid, Reciprocal Rank Fusion (RRF), MMR, and Cross-Encoder reranking.
- **Safety**: Prompt-injection isolation (`<retrieved_context>` boundary), verifiable citations, and zero secret exposure.
- **Evaluation**: IR metrics (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`) + RAGAS (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`).
"""
        )

    with c2:
        st.subheader("Project Metadata")
        st.markdown(f"- **Version**: `{cfg.get('app_version', '0.1.0')}`")
        st.markdown(f"- **Environment**: `{cfg.get('app_env', 'development')}`")
        st.markdown(f"- **Database Backend**: `{cfg.get('database_backend', 'N/A')}`")
        st.markdown(f"- **Developer**: `{cfg.get('developer_name', 'Configured via DEVELOPER_NAME')}`")
        st.markdown(f"- **Contact**: `{cfg.get('developer_contact', 'Configured via DEVELOPER_CONTACT')}`")
        st.markdown("- **License**: MIT")
