"""Tests for PDF, DOCX, TXT, and Markdown document text extractors."""

from __future__ import annotations

from pathlib import Path

import docx
import fitz

from app.core.exceptions import DocumentExtractionError
from app.ingestion.extractors import extract_document


def test_extract_pdf_preserves_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page one introduces Retrieval Augmented Generation.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page two covers pgvector HNSW indexing.")
    doc.save(pdf_path)
    doc.close()

    extracted = extract_document(pdf_path, "pdf")
    assert extracted.page_count == 2
    assert len(extracted.pages) == 2
    assert extracted.pages[0].page_number == 1
    assert "Retrieval Augmented Generation" in extracted.pages[0].text
    assert extracted.pages[1].page_number == 2
    assert "pgvector HNSW" in extracted.pages[1].text


def test_extract_docx_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_paragraph("Hybrid search combines dense vectors with BM25.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "MRR"
    document.save(str(docx_path))

    extracted = extract_document(docx_path, "docx")
    assert extracted.page_count == 1
    assert "Hybrid search combines dense vectors" in extracted.pages[0].text
    assert "Metric | MRR" in extracted.pages[0].text


def test_extract_txt_and_md(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Plain text knowledge document.", encoding="utf-8")
    md_path = tmp_path / "guide.md"
    md_path.write_text("# Heading\nMarkdown content for RAG.", encoding="utf-8")

    txt_doc = extract_document(txt_path, "txt")
    md_doc = extract_document(md_path, "md")
    assert "Plain text knowledge" in txt_doc.pages[0].text
    assert "Markdown content" in md_doc.pages[0].text


def test_extract_invalid_pdf_raises(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not-a-real-pdf-file")
    try:
        extract_document(bad_pdf, "pdf")
        assert False, "Expected DocumentExtractionError"
    except DocumentExtractionError:
        pass
