"""Extensible document chunking strategies preserving source metadata."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.exceptions import ValidationError
from app.ingestion.extractors import ExtractedPage

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(slots=True)
class TextChunk:
    """Chunk produced by a chunking strategy with full provenance metadata."""

    content: str
    chunk_index: int
    page_number: int | None
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~4 chars per token) safe without network access."""
    return max(1, len(text.split())) if text.strip() else 0


class BaseChunker(ABC):
    """Abstract base class for chunking strategies."""

    strategy_name: str

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size < 50:
            raise ValidationError("chunk_size must be at least 50 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValidationError("chunk_overlap must be >= 0 and strictly less than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        """Split a single block of text into chunks."""

    def chunk_pages(
        self,
        pages: list[ExtractedPage],
        base_metadata: dict[str, Any] | None = None,
    ) -> list[TextChunk]:
        """Chunk extracted pages while preserving page numbers and source metadata."""
        chunks: list[TextChunk] = []
        chunk_idx = 0
        shared_meta = dict(base_metadata or {})

        for page in pages:
            if not page.text.strip():
                continue
            pieces = self.split_text(page.text)
            for piece in pieces:
                stripped = piece.strip()
                if not stripped:
                    continue
                meta = {
                    **shared_meta,
                    **page.metadata,
                    "page_number": page.page_number,
                    "chunk_index": chunk_idx,
                    "chunk_strategy": self.strategy_name,
                }
                chunks.append(
                    TextChunk(
                        content=stripped,
                        chunk_index=chunk_idx,
                        page_number=page.page_number,
                        token_count=estimate_tokens(stripped),
                        metadata=meta,
                    )
                )
                chunk_idx += 1
        return chunks


class FixedSizeChunker(BaseChunker):
    """Fixed character window chunking with configurable overlap."""

    strategy_name = "fixed"

    def split_text(self, text: str) -> list[str]:
        step = self.chunk_size - self.chunk_overlap
        results: list[str] = []
        start = 0
        length = len(text)
        while start < length:
            end = min(start + self.chunk_size, length)
            results.append(text[start:end])
            if end == length:
                break
            start += step
        return results


class RecursiveChunker(BaseChunker):
    """Hierarchical separator-based chunking via LangChain RecursiveCharacterTextSplitter."""

    strategy_name = "recursive"

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split_text(self, text: str) -> list[str]:
        return self._splitter.split_text(text)


class SentenceChunker(BaseChunker):
    """Sentence-aware chunking that groups complete sentences up to chunk_size."""

    strategy_name = "sentence"

    def split_text(self, text: str) -> list[str]:
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
        if not sentences:
            return []

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            s_len = len(sentence)
            if current and current_len + s_len + 1 > self.chunk_size:
                chunks.append(" ".join(current))
                # Build sentence overlap from tail of previous chunk
                overlap_sentences: list[str] = []
                overlap_len = 0
                for prev in reversed(current):
                    if overlap_len + len(prev) + 1 <= self.chunk_overlap:
                        overlap_sentences.insert(0, prev)
                        overlap_len += len(prev) + 1
                    else:
                        break
                current = overlap_sentences
                current_len = overlap_len

            if s_len > self.chunk_size and not current:
                # Fallback split for extraordinarily long single sentences
                fixed = FixedSizeChunker(self.chunk_size, self.chunk_overlap)
                chunks.extend(fixed.split_text(sentence))
            else:
                current.append(sentence)
                current_len += s_len + 1

        if current:
            chunks.append(" ".join(current))
        return chunks


CHUNKER_REGISTRY: dict[str, type[BaseChunker]] = {
    "fixed": FixedSizeChunker,
    "recursive": RecursiveChunker,
    "sentence": SentenceChunker,
}


def get_chunker(
    strategy: str = "recursive",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> BaseChunker:
    """Factory returning an initialized chunker by strategy name."""
    cls = CHUNKER_REGISTRY.get(strategy.lower())
    if cls is None:
        available = ", ".join(sorted(CHUNKER_REGISTRY))
        raise ValidationError(f"Unknown chunking strategy '{strategy}'. Available: {available}.")
    return cls(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
