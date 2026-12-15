"""Document Library page for collections, uploads, search, and status monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.api_client import BackendClient


def render(client: BackendClient) -> None:
    st.title("Document Library")
    st.caption("Organize collections, upload multi-format documents, and inspect indexing metadata.")

    try:
        collections = client.list_collections()
        cfg = client.get_settings()
    except Exception as exc:
        st.error(f"Failed to load collections or settings: {exc}")
        return

    with st.expander("Manage Collections", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            with st.form("create_collection_form"):
                new_name = st.text_input("New Collection Name", placeholder="e.g. Research Papers")
                new_desc = st.text_input("Description (optional)")
                if st.form_submit_button("Create Collection"):
                    if not new_name.strip():
                        st.warning("Please enter a collection name.")
                    else:
                        try:
                            client.create_collection(new_name.strip(), new_desc.strip() or None)
                            st.success(f"Created collection '{new_name.strip()}'.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
        with col_b:
            if collections:
                del_map = {f"{c['name']} ({c['document_count']} docs)": c["id"] for c in collections}
                chosen_del = st.selectbox("Delete Collection", list(del_map.keys()))
                if st.button("Delete Selected Collection", type="secondary"):
                    try:
                        client.delete_collection(del_map[chosen_del])
                        st.success("Collection deleted.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    if not collections:
        st.info("Create a collection above before uploading documents.")
        return

    col_options = {c["name"]: c["id"] for c in collections}

    st.subheader("Upload & Index Documents")
    with st.form("upload_docs_form"):
        target_col_name = st.selectbox("Target Collection", list(col_options.keys()))
        files = st.file_uploader(
            "Select PDF, DOCX, TXT, or Markdown files",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
        )
        u1, u2, u3 = st.columns(3)
        strategies = ["recursive", "fixed", "sentence"]
        default_strat = cfg.get("default_chunk_strategy", "recursive")
        strat_idx = strategies.index(default_strat) if default_strat in strategies else 0
        chunk_strategy = u1.selectbox(
            "Chunking Strategy",
            strategies,
            index=strat_idx,
            help="Recursive preserves paragraph/sentence boundaries; Fixed uses sliding character windows; Sentence groups complete sentences.",
        )
        chunk_size = u2.number_input(
            "Chunk Size (chars)",
            min_value=100,
            max_value=8000,
            value=int(cfg.get("default_chunk_size", 800)),
            step=50,
            help="800 chars (~150-200 tokens) balances semantic precision with enough context.",
        )
        chunk_overlap = u3.number_input(
            "Chunk Overlap (chars)",
            min_value=0,
            max_value=2000,
            value=int(cfg.get("default_chunk_overlap", 120)),
            step=20,
            help="120 chars (~15% overlap) prevents facts split across chunk boundaries from being lost.",
        )
        sync_mode = st.checkbox("Process synchronously (wait for indexing)", value=True)
        submitted = st.form_submit_button("Upload & Index", type="primary")

        if submitted:
            if not files:
                st.warning("Please attach at least one file.")
            elif chunk_overlap >= chunk_size:
                st.error("Chunk overlap must be strictly less than chunk size.")
            else:
                payload_files = [
                    (f.name, f.getvalue(), f.type or "application/octet-stream") for f in files
                ]
                with st.spinner("Uploading and indexing documents..."):
                    try:
                        res = client.upload_documents(
                            files=payload_files,
                            collection_id=col_options[target_col_name],
                            chunk_strategy=chunk_strategy,
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                            process_sync=sync_mode,
                        )
                        if res.get("uploaded"):
                            st.success(f"Processed {len(res['uploaded'])} document(s).")
                        for err in res.get("errors", []):
                            st.warning(f"{err['filename']}: {err['error']}")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    st.divider()
    st.subheader("Indexed Documents")
    f1, f2 = st.columns([1, 2])
    filter_choices = {"All Collections": None, **col_options}
    selected_filter = f1.selectbox("Filter by Collection", list(filter_choices.keys()))
    search_query = f2.text_input("Search by filename", placeholder="Type filename...")

    try:
        docs = client.list_documents(
            collection_id=filter_choices[selected_filter],
            search=search_query or None,
        )
    except Exception as exc:
        st.error(str(exc))
        return

    if not docs:
        st.info("No documents match the current filter.")
        return

    table_rows = [
        {
            "Filename": d["filename"],
            "Type": d["file_type"].upper(),
            "Status": d["status"],
            "Pages": d["page_count"],
            "Chunks": d["chunk_count"],
            "Strategy": f"{d['chunk_strategy']} ({d['chunk_size']}/{d['chunk_overlap']})",
            "Uploaded": str(d["created_at"])[:19].replace("T", " "),
            "ID": d["id"],
        }
        for d in docs
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    doc_map = {f"{d['filename']} ({d['status']}, {d['id'][:8]})": d for d in docs}
    selected_doc_label = st.selectbox("Inspect or Delete Document", list(doc_map.keys()))
    selected_doc = doc_map[selected_doc_label]

    d_left, d_right = st.columns([3, 1])
    with d_left:
        with st.expander("Document Metadata", expanded=False):
            st.json(selected_doc)
    with d_right:
        if st.button("Delete Document", type="secondary"):
            try:
                client.delete_document(selected_doc["id"])
                st.success(f"Deleted '{selected_doc['filename']}'.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
