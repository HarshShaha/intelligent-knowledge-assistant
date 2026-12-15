"""Benchmark dataset schema and sample dataset loader."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class BenchmarkSample:
    """Single ground-truth evaluation item."""

    question: str
    expected_answer: str
    relevant_document_ids: list[str] = field(default_factory=list)
    relevant_filenames: list[str] = field(default_factory=list)
    relevant_pages: list[int] = field(default_factory=list)
    relevant_passage: str | None = None


def load_sample_benchmark(path: Path | None = None) -> dict[str, Any]:
    """Load the clearly labelled example benchmark dataset."""
    target = path or Path("data/sample_benchmark.json")
    if not target.exists():
        return {"is_example_dataset": True, "description": "Sample dataset not found.", "samples": []}
    return json.loads(target.read_text(encoding="utf-8"))
