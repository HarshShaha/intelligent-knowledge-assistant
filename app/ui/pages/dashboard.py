"""Dashboard page showing platform metrics, system health, and recent activity."""

from __future__ import annotations

import streamlit as st

from app.ui.api_client import BackendClient


def render(client: BackendClient) -> None:
    st.title("Knowledge Platform Dashboard")
    st.caption("Real-time overview of indexed documents, collections, retrieval health, and activity.")

    try:
        health = client.health()
    except Exception as exc:
        st.error(f"Cannot connect to FastAPI backend at `{client.base_url}`: {exc}")
        return

    stats = health.get("stats", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", stats.get("total_documents", 0))
    c2.metric("Collections", stats.get("total_collections", 0))
    c3.metric("Indexed Chunks", stats.get("total_chunks", 0))
    c4.metric("Conversations", stats.get("total_conversations", 0))

    st.divider()
    left, right = st.columns([1.2, 1.8])

    with left:
        st.subheader("System Status")
        db_ok = health.get("database_ok", False)
        llm_ready = health.get("llm_ready", False)
        st.markdown(f"- **API Version**: `{health.get('version', 'N/A')}`")
        st.markdown(f"- **Database Backend**: `{health.get('database_backend', 'unknown')}` ({'Connected' if db_ok else 'Error'})")
        st.markdown(f"- **LLM Provider**: `{health.get('llm_provider')}` / `{health.get('llm_model')}`")

        if llm_ready:
            st.success("LLM credentials/endpoint configured and ready.")
        else:
            st.warning(
                "LLM_API_KEY is not configured. Document upload, embeddings, and the Retrieval "
                "Inspector work normally; set `LLM_API_KEY` in `.env` (or switch to Ollama in Settings) "
                "to enable grounded answer generation."
            )

    with right:
        st.subheader("Recent Activity")
        events = health.get("recent_activity", [])
        if not events:
            st.info("No activity recorded yet. Upload documents in Document Library to get started.")
        else:
            for ev in events[:10]:
                ts = str(ev.get("created_at", ""))[:19].replace("T", " ")
                st.markdown(f"**[{ev.get('event_type')}]** {ev.get('description')}  \n`{ts} UTC`")
