"""Streamlit application entrypoint with multi-page navigation and SaaS styling."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from app.ui.api_client import BackendClient  # noqa: E402
from app.ui.views import (  # noqa: E402
    about,
    ai_chat,
    dashboard,
    document_library,
    evaluation_dashboard,
    retrieval_inspector,
    settings_page,
)

st.set_page_config(
    page_title="Intelligent Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _apply_theme(dark_mode: bool) -> None:
    if dark_mode:
        bg, card, text, border = "#0e1117", "#161b22", "#e6edf3", "#30363d"
    else:
        bg, card, text, border = "#f8fafc", "#ffffff", "#0f172a", "#e2e8f0"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        div[data-testid="stMetric"] {{
            background-color: {card};
            border: 1px solid {border};
            border-radius: 10px;
            padding: 14px 18px;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    with st.sidebar:
        st.markdown("### Intelligent Knowledge Assistant")
        dark_mode = st.toggle("Dark Theme", value=False)
        _apply_theme(dark_mode)

        pages = {
            "Dashboard": dashboard.render,
            "Document Library": document_library.render,
            "AI Chat": ai_chat.render,
            "Retrieval Inspector": retrieval_inspector.render,
            "Evaluation Dashboard": evaluation_dashboard.render,
            "Settings": settings_page.render,
            "About": about.render,
        }
        selected = st.radio("Navigation", list(pages.keys()), label_visibility="collapsed")
        st.divider()

    client = BackendClient()
    pages[selected](client)


if __name__ == "__main__":
    main()
