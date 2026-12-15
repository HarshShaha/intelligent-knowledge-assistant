"""End-to-end 9-stage document ingestion pipeline."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import (
    DocumentExtractionError,
    DuplicateDocumentError,
    NotFoundError,
    ValidationError,
)
from app.core.logging import get_logger
from app.db.models import Document, DocumentChunk
from app.db.repositories import ActivityRepository, CollectionRepository, DocumentRepository
from app.embeddings.base import BaseEmbedder
from app.embeddings.sentence_transformer import get_embedder
from app.ingestion.chunkers import get_chunker
from app.ingestion.cleaners import clean_text
from app.ingestion.extractors import ExtractedPage, extract_document
from app.ingestion.validators import (
    compute_sha256,
    sanitize_filename,
    validate_file_extension,
    validate_file_size,
)

logger = get_logger(__name__)


class DocumentIngestionPipeline:
    """Orchestrates document validation, extraction, cleaning, chunking, embedding, and storage."""

    def __init__(self, db: Session, embedder: BaseEmbedder | None = None) -> None:
        self.db = db
        self.settings = get_settings()
        self.embedder = embedder or get_embedder()
        self.collections = CollectionRepository(db)
        self.documents = DocumentRepository(db)
        self.activities = ActivityRepository(db)

    def prepare_upload(
        self,
        *,
        filename: str,
        content: bytes,
        collection_id: str,
        chunk_strategy: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> Document:
        """Stages 1-2: Validate file, detect duplicates by hash, persist file & pending record."""
        collection = self.collections.get(collection_id)
        if collection is None:
            raise NotFoundError(f"Collection '{collection_id}' not found.")

        # 1. File validation
        safe_name = sanitize_filename(filename)
        file_type = validate_file_extension(safe_name)
        validate_file_size(content, self.settings.max_upload_size_bytes)

        strategy = chunk_strategy or self.settings.default_chunk_strategy
        c_size = chunk_size or self.settings.default_chunk_size
        c_overlap = (
            chunk_overlap if chunk_overlap is not None else self.settings.default_chunk_overlap
        )
        # Validate chunker settings upfront
        get_chunker(strategy=strategy, chunk_size=c_size, chunk_overlap=c_overlap)

        # 2. File hashing & duplicate detection
        file_hash = compute_sha256(content)
        existing = self.documents.find_duplicate(collection_id=collection_id, file_hash=file_hash)
        if existing is not None:
            raise DuplicateDocumentError(
                f"Duplicate document detected: '{safe_name}' matches already indexed "
                f"'{existing.filename}' (document_id={existing.id})."
            )

        doc_id = str(uuid.uuid4())
        target_dir = self.settings.upload_dir / collection_id
        target_dir.mkdir(parents=True, exist_ok=True)
        storage_path = target_dir / f"{doc_id}_{safe_name}"
        storage_path.write_bytes(content)

        doc = self.documents.create(
            id=doc_id,
            collection_id=collection_id,
            filename=safe_name,
            file_type=file_type,
            file_size_bytes=len(content),
            file_hash=file_hash,
            storage_path=str(storage_path),
            status="pending",
            chunk_strategy=strategy,
            chunk_size=c_size,
            chunk_overlap=c_overlap,
            embedding_model=self.embedder.model_name,
            metadata_json={"original_filename": filename},
        )
        self.activities.log(
            "document_uploaded",
            f"Uploaded '{safe_name}' ({len(content)} bytes) to collection '{collection.name}'.",
            {"document_id": doc.id, "collection_id": collection_id},
        )
        return doc

    def process_document(self, document_id: str) -> Document:
        """Stages 3-9: Extract, clean, extract metadata, chunk, embed, store vectors, update status."""
        doc = self.documents.get(document_id)
        if doc is None:
            raise NotFoundError(f"Document '{document_id}' not found.")

        self.documents.update_status(document_id, "processing")
        file_path = Path(doc.storage_path)

        try:
            # 3. Text extraction
            extracted = extract_document(file_path, doc.file_type)

            # 4. Text cleaning
            cleaned_pages: list[ExtractedPage] = []
            for page in extracted.pages:
                cleaned = clean_text(page.text)
                if cleaned:
                    cleaned_pages.append(
                        ExtractedPage(
                            text=cleaned,
                            page_number=page.page_number,
                            metadata=page.metadata,
                        )
                    )

            if not cleaned_pages:
                raise DocumentExtractionError(
                    f"Document '{doc.filename}' has no usable text after cleaning."
                )

            # 5. Metadata extraction
            doc_metadata: dict[str, Any] = {
                **doc.metadata_json,
                **extracted.metadata,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "file_hash": doc.file_hash,
            }

            # 6. Chunking
            chunker = get_chunker(
                strategy=doc.chunk_strategy,
                chunk_size=doc.chunk_size,
                chunk_overlap=doc.chunk_overlap,
            )
            chunks = chunker.chunk_pages(
                cleaned_pages,
                base_metadata={
                    "document_id": doc.id,
                    "collection_id": doc.collection_id,
                    "filename": doc.filename,
                    "file_type": doc.file_type,
                },
            )
            if not chunks:
                raise DocumentExtractionError(
                    f"Chunking produced 0 chunks for '{doc.filename}'."
                )

            # 7. Embedding generation
            texts = [c.content for c in chunks]
            embeddings = self.embedder.embed_documents(texts)
            if len(embeddings) != len(chunks):
                raise RuntimeError("Embedding count mismatch.")

            # 8. Vector storage
            orm_chunks: list[DocumentChunk] = []
            for chunk, vector in zip(chunks, embeddings, strict=True):
                chunk_id = str(uuid.uuid4())
                chunk_meta = {**chunk.metadata, "chunk_id": chunk_id}
                orm_chunks.append(
                    DocumentChunk(
                        id=chunk_id,
                        document_id=doc.id,
                        collection_id=doc.collection_id,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        content=chunk.content,
                        token_count=chunk.token_count,
                        embedding=vector,
                        metadata_json=chunk_meta,
                    )
                )
            self.documents.add_chunks(orm_chunks)

            # 9. Indexing status update
            updated = self.documents.update_status(
                doc.id,
                "indexed",
                page_count=extracted.page_count,
                chunk_count=len(orm_chunks),
                metadata_json=doc_metadata,
            )
            self.activities.log(
                "document_indexed",
                f"Indexed '{doc.filename}' into {len(orm_chunks)} chunks ({doc.chunk_strategy}).",
                {"document_id": doc.id, "chunk_count": len(orm_chunks)},
            )
            logger.info("Successfully indexed document %s (%d chunks).", doc.id, len(orm_chunks))
            return updated

        except (DocumentExtractionError, ValidationError) as exc:
            logger.warning("Document %s failed validation/extraction: %s", doc.id, exc)
            return self.documents.update_status(doc.id, "failed", error_message=str(exc))
        except Exception as exc:
            logger.exception("Unexpected error processing document %s", doc.id)
            return self.documents.update_status(doc.id, "failed", error_message=str(exc))

    def ingest_sync(
        self,
        *,
        filename: str,
        content: bytes,
        collection_id: str,
        chunk_strategy: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> Document:
        """Run upload preparation and full indexing synchronously."""
        doc = self.prepare_upload(
            filename=filename,
            content=content,
            collection_id=collection_id,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return self.process_document(doc.id)
