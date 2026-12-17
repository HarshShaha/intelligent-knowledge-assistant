"""Regression test ensuring Streamlit UI entrypoint imports cleanly even from app/ui cwd."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


def test_streamlit_entrypoint_imports_without_app_shadowing(monkeypatch) -> None:
    ui_dir = str(Path("app/ui").resolve())
    monkeypatch.setattr(sys, "path", [ui_dir, *[p for p in sys.path if p != ui_dir]])
    module = importlib.import_module("app.ui.main")
    assert hasattr(module, "main")
