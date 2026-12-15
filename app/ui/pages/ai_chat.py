"""AI Chat page for conversational grounded RAG with citations and context inspection."""

from __future__ import annotations

import streamlit as st

from app.ui.api_client import BackendClient


def render(client: BackendClient) -> None:
    st.title("Conversational AI Chat")
    st.caption("Ask questions grounded in your document collections with verifiable citations.")

    try:
        collections = client.list_collections()
        conversations = client.list_conversations()
        cfg = client.get_settings()
    except Exception as exc:
        st.error(f"Backend connection error: {exc}")
        return

    with st.sidebar:
        st.subheader("Chat Controls")
        if st.button("New Conversation", use_container_width=True):
            st.session_state["active_conversation_id"] = None
            st.rerun()

        conv_options = {"(New Session)": None}
        for conv in conversations:
            conv_options[f"{conv['title']} ({conv['id'][:6]})"] = conv["id"]

        active_id = st.session_state.get("active_conversation_id")
        keys = list(conv_options.keys())
        default_idx = next(
            (i for i, k in enumerate(keys) if conv_options[k] == active_id), 0
        )
        chosen_conv_label = st.selectbox("Conversation History", keys, index=default_idx)
        st.session_state["active_conversation_id"] = conv_options[chosen_conv_label]

        if st.session_state.get("active_conversation_id"):
            if st.button("Delete Conversation", use_container_width=True):
                try:
                    client.delete_conversation(st.session_state["active_conversation_id"])
                    st.session_state["active_conversation_id"] = None
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        st.divider()
        col_map = {"All Collections": None, **{c["name"]: c["id"] for c in collections}}
        chosen_col = st.selectbox("Collection Scope", list(col_map.keys()))

        strategies = ["hybrid_rrf", "dense", "bm25", "hybrid", "mmr", "hybrid_rerank"]
        default_strat = cfg.get("default_retrieval_strategy", "hybrid_rrf")
        strat_idx = strategies.index(default_strat) if default_strat in strategies else 0
        strategy = st.selectbox("Retrieval Strategy", strategies, index=strat_idx)

        with st.expander("Advanced RAG Settings", expanded=False):
            top_k = st.slider("Top-K", 1, 20, int(cfg.get("default_top_k", 5)))
            candidates_k = st.slider("Candidates-K", 5, 50, int(cfg.get("default_candidates_k", 20)))
            threshold = st.slider(
                "Similarity Threshold", 0.0, 1.0, float(cfg.get("default_similarity_threshold", 0.25)), 0.05
            )
            use_reranker = st.checkbox("Cross-Encoder Reranking", value=(strategy == "hybrid_rerank"))
            use_mmr = st.checkbox("MMR Diversity", value=(strategy == "mmr"))
            use_query_rewrite = st.checkbox("Conversational Query Rewrite", value=True)
            use_multi_query = st.checkbox("Multi-Query Expansion", value=False)
            use_compression = st.checkbox("Contextual Compression", value=False)
            use_faiss = st.checkbox("Experimental FAISS Backend", value=False)
            allow_general = st.checkbox("Allow General Knowledge Fallback", value=False)

    # Load existing messages for active conversation
    messages: list[dict] = []
    if st.session_state.get("active_conversation_id"):
        try:
            detail = client.get_conversation(st.session_state["active_conversation_id"])
            messages = detail.get("messages", [])
        except Exception as exc:
            st.error(str(exc))

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("rewritten_query"):
                    st.caption(f"Search query: `{msg['rewritten_query']}` | Strategy: `{msg.get('retrieval_strategy')}` | Latency: `{msg.get('latency_ms', 0):.0f} ms`")
                citations = msg.get("citations_json") or []
                if citations:
                    with st.expander(f"Source Citations ({len(citations)})"):
                        for cit in citations:
                            page_str = f"Page {cit['page_number']}" if cit.get("page_number") else "Page N/A"
                            st.markdown(
                                f"**[Source {cit['source_number']}]** `{cit['filename']}` ({page_str}, score `{cit['score']:.4f}`)  \n"
                                f"> {cit['excerpt']}"
                            )
                chunks = msg.get("retrieved_chunks_json") or []
                if chunks:
                    with st.expander(f"Retrieved Passages ({len(chunks)})"):
                        for ch in chunks:
                            st.markdown(
                                f"**Rank #{ch['rank']}** | `{ch['filename']}` (Page {ch.get('page_number')}) | Score: `{ch['score']:.4f}`"
                            )
                            st.text(ch["content"])

    prompt = st.chat_input("Ask a question about your documents...")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and generating grounded answer..."):
                try:
                    res = client.chat(
                        {
                            "question": prompt,
                            "conversation_id": st.session_state.get("active_conversation_id"),
                            "collection_id": col_map[chosen_col],
                            "strategy": strategy,
                            "top_k": top_k,
                            "candidates_k": candidates_k,
                            "similarity_threshold": threshold,
                            "use_reranker": use_reranker,
                            "use_mmr": use_mmr,
                            "use_query_rewrite": use_query_rewrite,
                            "use_multi_query": use_multi_query,
                            "use_contextual_compression": use_compression,
                            "use_faiss_experimental": use_faiss,
                            "allow_general_knowledge": allow_general,
                        }
                    )
                    st.session_state["active_conversation_id"] = res["conversation_id"]
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not generate answer: {exc}")
