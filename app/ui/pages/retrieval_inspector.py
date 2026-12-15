"""Retrieval Inspector page to debug chunk rankings and scores without LLM calls."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.api_client import BackendClient


def render(client: BackendClient) -> None:
    st.title("Retrieval Inspector")
    st.caption("Inspect retrieved chunks, similarity/BM25/RRF/reranker scores, and metadata filters.")

    try:
        collections = client.list_collections()
    except Exception as exc:
        st.error(str(exc))
        return

    col_map = {"All Collections": None, **{c["name"]: c["id"] for c in collections}}

    with st.form("inspect_form"):
        query = st.text_input("Search Query", placeholder="Enter a query to inspect retrieval results...")
        c1, c2, c3, c4 = st.columns(4)
        chosen_col = c1.selectbox("Collection", list(col_map.keys()))
        file_type = c2.selectbox("File Type", ["All", "pdf", "docx", "txt", "md"])
        strategy = c3.selectbox(
            "Strategy",
            ["hybrid_rrf", "dense", "bm25", "hybrid", "mmr", "hybrid_rerank"],
        )
        top_k = c4.number_input("Top-K", min_value=1, max_value=50, value=5)

        o1, o2, o3, o4 = st.columns(4)
        candidates_k = o1.number_input("Candidates-K", min_value=1, max_value=200, value=20)
        threshold = o2.slider("Min Similarity", 0.0, 1.0, 0.0, 0.05)
        use_reranker = o3.checkbox("Cross-Encoder Rerank", value=False)
        use_faiss = o4.checkbox("Experimental FAISS", value=False)

        submitted = st.form_submit_button("Run Retrieval", type="primary")

    if submitted:
        if not query.strip():
            st.warning("Please enter a query.")
            return
        with st.spinner("Running retrieval..."):
            try:
                res = client.retrieve_inspect(
                    {
                        "query": query.strip(),
                        "collection_id": col_map[chosen_col],
                        "file_type": None if file_type == "All" else file_type,
                        "strategy": strategy,
                        "top_k": int(top_k),
                        "candidates_k": int(candidates_k),
                        "similarity_threshold": float(threshold),
                        "use_reranker": use_reranker,
                        "rerank_top_n": int(top_k),
                        "use_faiss_experimental": use_faiss,
                    }
                )
            except Exception as exc:
                st.error(str(exc))
                return

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Chunks Returned", len(res["chunks"]))
        m2.metric("Strategy", res["strategy"])
        m3.metric("Backend", res["backend"])
        m4.metric("Latency", f"{res['latency_ms']:.2f} ms")

        chunks = res["chunks"]
        if not chunks:
            st.info("No matching chunks found for this query and filter combination.")
            return

        rows = [
            {
                "Rank": c["rank"],
                "Filename": c["filename"],
                "Page": c.get("page_number"),
                "Chunk #": c["chunk_index"],
                "Final Score": c["score"],
                "Dense": c.get("dense_score"),
                "BM25": c.get("bm25_score"),
                "RRF": c.get("rrf_score"),
                "Rerank": c.get("rerank_score"),
            }
            for c in chunks
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        for c in chunks:
            with st.expander(
                f"Rank #{c['rank']} | {c['filename']} (Page {c.get('page_number')}) | Score: {c['score']:.4f}"
            ):
                st.write(c["content"])
                st.json(c["metadata"])
