"""Evaluation Dashboard page with benchmark runner and Plotly comparison charts."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui.api_client import BackendClient


def render(client: BackendClient) -> None:
    st.title("RAG Evaluation & Benchmark Dashboard")
    st.caption("Measure retrieval IR metrics, RAGAS generation quality, latency, and token usage.")

    try:
        collections = client.list_collections()
        presets_resp = client.get_eval_presets()
        sample_data = client.get_sample_dataset()
        results = client.list_evaluations()
    except Exception as exc:
        st.error(f"Failed to load evaluation data: {exc}")
        return

    presets = presets_resp.get("presets", {})
    col_map = {"All Collections": None, **{c["name"]: c["id"] for c in collections}}

    st.subheader("Run Benchmark Experiment")
    if sample_data.get("is_example_dataset"):
        st.info(
            f"**{sample_data.get('label', 'Example Dataset')}**: "
            f"{sample_data.get('description', '')}"
        )

    default_samples_json = json.dumps(sample_data.get("samples", []), indent=2)

    with st.form("eval_run_form"):
        e1, e2, e3 = st.columns(3)
        chosen_preset = e1.selectbox("Experiment Preset", list(presets.keys()))
        chosen_col = e2.selectbox("Collection Scope", list(col_map.keys()))
        top_k = e3.number_input("Top-K", min_value=1, max_value=20, value=5)

        o1, o2, o3 = st.columns(3)
        run_generation = o1.checkbox("Run LLM Generation", value=False)
        run_ragas = o2.checkbox("Run RAGAS Quality Metrics", value=False)
        run_all_presets = o3.checkbox("Run All 5 Experiments Comparison", value=False)

        samples_text = st.text_area(
            "Benchmark Samples (JSON array)",
            value=default_samples_json,
            height=220,
        )
        submitted = st.form_submit_button("Execute Benchmark", type="primary")

    if submitted:
        try:
            samples = json.loads(samples_text)
            if not isinstance(samples, list) or not samples:
                st.error("Benchmark samples must be a non-empty JSON list.")
                return
        except json.JSONDecodeError as exc:
            st.error(f"Invalid JSON in benchmark samples: {exc}")
            return

        targets = list(presets.keys()) if run_all_presets else [chosen_preset]
        with st.spinner(f"Running {len(targets)} experiment(s)..."):
            for name in targets:
                preset_cfg = presets[name]
                try:
                    client.run_evaluation(
                        {
                            "experiment_name": name,
                            "preset": name,
                            "collection_id": col_map[chosen_col],
                            "strategy": preset_cfg["strategy"],
                            "top_k": int(top_k),
                            "use_reranker": preset_cfg["use_reranker"],
                            "use_mmr": preset_cfg["use_mmr"],
                            "use_multi_query": preset_cfg["use_multi_query"],
                            "use_contextual_compression": preset_cfg["use_contextual_compression"],
                            "run_generation": run_generation,
                            "run_ragas": run_ragas,
                            "samples": samples,
                        }
                    )
                except Exception as exc:
                    st.error(f"Experiment '{name}' failed: {exc}")
                    return
        st.success(f"Completed {len(targets)} evaluation run(s).")
        st.rerun()

    st.divider()
    st.subheader("Measured Experiment Results")
    if not results:
        st.info("No evaluation experiments recorded yet. Run an experiment above.")
        return

    summary_rows = []
    ir_chart_rows = []
    ragas_chart_rows = []
    perf_chart_rows = []

    for r in results:
        ir = r.get("retrieval_metrics_json") or {}
        ragas = r.get("ragas_metrics_json") or {}
        perf = r.get("performance_metrics_json") or {}
        cfg = r.get("config_json") or {}

        label = f"{r['experiment_name']} ({r['id'][:6]})"
        summary_rows.append(
            {
                "Experiment": r["experiment_name"],
                "Strategy": cfg.get("strategy"),
                "Status": r["status"],
                "Precision@K": ir.get("precision_at_k"),
                "Recall@K": ir.get("recall_at_k"),
                "MRR": ir.get("mrr"),
                "NDCG@K": ir.get("ndcg_at_k"),
                "Faithfulness": ragas.get("faithfulness"),
                "Answer Relevancy": ragas.get("answer_relevancy"),
                "Avg Retrieval (ms)": perf.get("avg_retrieval_latency_ms"),
                "Avg Total (ms)": perf.get("avg_total_latency_ms"),
                "Total Tokens": perf.get("total_tokens"),
                "Notes": r.get("notes") or "",
            }
        )

        for metric_key, metric_label in [
            ("precision_at_k", "Precision@K"),
            ("recall_at_k", "Recall@K"),
            ("mrr", "MRR"),
            ("ndcg_at_k", "NDCG@K"),
        ]:
            if ir.get(metric_key) is not None:
                ir_chart_rows.append({"Experiment": label, "Metric": metric_label, "Score": ir[metric_key]})

        for metric_key, metric_label in [
            ("faithfulness", "Faithfulness"),
            ("answer_relevancy", "Answer Relevancy"),
            ("context_precision", "Context Precision"),
            ("context_recall", "Context Recall"),
        ]:
            if ragas.get(metric_key) is not None:
                ragas_chart_rows.append({"Experiment": label, "Metric": metric_label, "Score": ragas[metric_key]})

        if perf.get("avg_retrieval_latency_ms") is not None:
            perf_chart_rows.append(
                {
                    "Experiment": label,
                    "Stage": "Retrieval (ms)",
                    "Latency (ms)": perf["avg_retrieval_latency_ms"],
                }
            )
        if perf.get("avg_generation_latency_ms") is not None:
            perf_chart_rows.append(
                {
                    "Experiment": label,
                    "Stage": "Generation (ms)",
                    "Latency (ms)": perf["avg_generation_latency_ms"],
                }
            )

    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        if ir_chart_rows:
            fig_ir = px.bar(
                pd.DataFrame(ir_chart_rows),
                x="Experiment",
                y="Score",
                color="Metric",
                barmode="group",
                title="Retrieval Performance (IR Metrics)",
                range_y=[0, 1.05],
            )
            st.plotly_chart(fig_ir, use_container_width=True)
        else:
            st.info("Retrieval IR metrics are N/A (provide relevant_filenames or relevant_document_ids matching uploaded documents).")

    with c2:
        if ragas_chart_rows:
            fig_ragas = px.bar(
                pd.DataFrame(ragas_chart_rows),
                x="Experiment",
                y="Score",
                color="Metric",
                barmode="group",
                title="Generation & RAGAS Quality",
                range_y=[0, 1.05],
            )
            st.plotly_chart(fig_ragas, use_container_width=True)
        else:
            st.info("RAGAS generation scores are N/A (enable LLM Generation + RAGAS with a configured LLM).")

    if perf_chart_rows:
        fig_perf = px.bar(
            pd.DataFrame(perf_chart_rows),
            x="Experiment",
            y="Latency (ms)",
            color="Stage",
            barmode="stack",
            title="Average Query Latency Breakdown (ms)",
        )
        st.plotly_chart(fig_perf, use_container_width=True)
