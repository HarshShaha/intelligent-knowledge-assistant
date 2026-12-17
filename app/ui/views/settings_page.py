"""Settings page for non-sensitive runtime RAG configuration."""

from __future__ import annotations

import streamlit as st

from app.ui.api_client import BackendClient


def render(client: BackendClient) -> None:
    st.title("Platform Settings")
    st.caption("Configure LLM provider, chunking defaults, and retrieval parameters.")

    try:
        cfg = client.get_settings()
    except Exception as exc:
        st.error(str(exc))
        return

    st.subheader("Credentials & Security Status")
    if cfg.get("llm_api_key_configured"):
        st.success("`LLM_API_KEY` is configured via environment variables (masked).")
    else:
        st.warning(
            "`LLM_API_KEY` is not set. Configure it inside `.env` (never in UI/source code) "
            "or select `ollama` below for local inference."
        )

    with st.form("runtime_settings_form"):
        c1, c2 = st.columns(2)
        providers = ["openai", "ollama", "openai_compatible"]
        p_idx = providers.index(cfg["llm_provider"]) if cfg["llm_provider"] in providers else 0
        llm_provider = c1.selectbox("LLM Provider", providers, index=p_idx)
        llm_model = c2.text_input("LLM Model Name", value=str(cfg["llm_model"]))

        st.text_input(
            "Embedding Model (read-only to preserve vector index compatibility)",
            value=f"{cfg['embedding_model']} (dim={cfg['embedding_dimension']})",
            disabled=True,
        )

        s1, s2, s3 = st.columns(3)
        chunk_strats = ["recursive", "fixed", "sentence"]
        cs_idx = (
            chunk_strats.index(cfg["default_chunk_strategy"])
            if cfg["default_chunk_strategy"] in chunk_strats
            else 0
        )
        chunk_strategy = s1.selectbox("Default Chunk Strategy", chunk_strats, index=cs_idx)
        chunk_size = s2.number_input("Default Chunk Size", 100, 8000, int(cfg["default_chunk_size"]), 50)
        chunk_overlap = s3.number_input(
            "Default Chunk Overlap", 0, 2000, int(cfg["default_chunk_overlap"]), 20
        )

        r1, r2, r3, r4 = st.columns(4)
        ret_strats = ["hybrid_rrf", "dense", "bm25", "hybrid", "mmr", "hybrid_rerank"]
        rs_idx = (
            ret_strats.index(cfg["default_retrieval_strategy"])
            if cfg["default_retrieval_strategy"] in ret_strats
            else 0
        )
        ret_strategy = r1.selectbox("Default Retrieval Strategy", ret_strats, index=rs_idx)
        top_k = r2.number_input("Default Top-K", 1, 50, int(cfg["default_top_k"]))
        threshold = r3.slider(
            "Similarity Threshold", 0.0, 1.0, float(cfg["default_similarity_threshold"]), 0.05
        )
        rerank_top_n = r4.number_input("Rerank Top-N", 1, 50, int(cfg["default_rerank_top_n"]))

        if st.form_submit_button("Save Runtime Settings", type="primary"):
            if chunk_overlap >= chunk_size:
                st.error("Chunk overlap must be strictly less than chunk size.")
            else:
                try:
                    client.update_settings(
                        {
                            "llm_provider": llm_provider,
                            "llm_model": llm_model.strip(),
                            "default_chunk_strategy": chunk_strategy,
                            "default_chunk_size": int(chunk_size),
                            "default_chunk_overlap": int(chunk_overlap),
                            "default_retrieval_strategy": ret_strategy,
                            "default_top_k": int(top_k),
                            "default_similarity_threshold": float(threshold),
                            "default_rerank_top_n": int(rerank_top_n),
                        }
                    )
                    st.success("Runtime settings updated.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
