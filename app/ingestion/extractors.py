"""Document text extractors preserving page numbers and source metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import docx
import fitz  # PyMuPDF

from app.core.exceptions import DocumentExtractionError


@dataclass(slots=True)
class ExtractedPage:
    """Extracted text from a single logical page or document section."""

    text: str
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExtractedDocument:
    """Full extracted document with page breakdown and document-level metadata."""

    pages: list[ExtractedPage]
    page_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def extract_pdf(file_path: Path) -> ExtractedDocument:
    """Extract text page-by-page from a PDF using PyMuPDF."""
    try:
        doc = fitz.open(file_path)
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to open PDF '{file_path.name}': {exc}") from exc

    try:
        if doc.is_encrypted:
            raise DocumentExtractionError(f"PDF '{file_path.name}' is encrypted and cannot be read.")

        pages: list[ExtractedPage] = []
        for idx in range(len(doc)):
            page = doc[idx]
            text = page.get_text("text") or ""
            if text.strip():
                pages.append(ExtractedPage(text=text, page_number=idx + 1))

        if not pages:
            raise DocumentExtractionError(
                f"No extractable text found in PDF '{file_path.name}' (possibly scanned images)."
            )

        raw_meta = doc.metadata or {}
        clean_meta = {k: v for k, v in raw_meta.items() if v}
        return ExtractedDocument(pages=pages, page_count=len(doc), metadata=clean_meta)
    finally:
        doc.close()


def extract_docx(file_path: Path) -> ExtractedDocument:
    """Extract paragraphs and table text from a DOCX file."""
    try:
        document = docx.Document(str(file_path))
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to open DOCX '{file_path.name}': {exc}") from exc

    parts: list[str] = []
    for para in document.paragraphs:
        if para.text.strip():
            parts.append(para.text)

    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))

    full_text = "\n\n".join(parts).strip()
    if not full_text:
        raise DocumentExtractionError(f"DOCX '{file_path.name}' contains no extractable text.")

    props = document.core_properties
    meta: dict[str, Any] = {}
    if props.title:
        meta["title"] = props.title
    if props.author:
        meta["author"] = props.author

    return ExtractedDocument(
        pages=[ExtractedPage(text=full_text, page_number=1)],
        page_count=1,
        metadata=meta,
    )


def extract_text_or_markdown(file_path: Path) -> ExtractedDocument:
    """Extract UTF-8/latin-1 text from TXT or Markdown files."""
    raw = file_path.read_bytes()
    text: str | None = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None or not text.strip():
        raise DocumentExtractionError(f"File '{file_path.name}' is empty or unreadable text.")

    return ExtractedDocument(
        pages=[ExtractedPage(text=text, page_number=1)],
        page_count=1,
        metadata={"encoding": "utf-8"},
    )


def extract_document(file_path: Path, file_type: str) -> ExtractedDocument:
    """Dispatch extraction by normalized file type."""
    normalized = file_type.lower().lstrip(".")
    if normalized == "pdf":
        return extract_pdf(file_path)
    if normalized == "docx":
        return extract_docx(file_path)
    if normalized in {"txt", "md"}:
        return extract_text_or_markdown(file_path)
    raise DocumentExtractionError(f"Unsupported file type '{file_type}'.")
