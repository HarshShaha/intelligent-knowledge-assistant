"""Document upload, listing, inspection, and deletion REST endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.api.dependencies import get_embedding_engine
from app.api.schemas import DocumentOut, UploadResponse
from app.core.exceptions import DuplicateDocumentError, NotFoundError, ValidationError
from app.db.repositories import ActivityRepository, DocumentRepository
from app.db.session import get_db, get_session_factory
from app.embeddings.base import BaseEmbedder
from app.ingestion.pipeline import DocumentIngestionPipeline

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _run_background_ingestion(document_id: str, embedder: BaseEmbedder) -> None:
    """Execute document extraction, chunking, and embedding in a fresh DB session."""
    session = get_session_factory()()
    try:
        pipeline = DocumentIngestionPipeline(session, embedder=embedder)
        pipeline.process_document(document_id)
    finally:
        session.close()


def _to_doc_out(doc: object) -> DocumentOut:
    return DocumentOut.model_validate(doc, from_attributes=True)


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    collection_id: str = Form(...),
    chunk_strategy: str | None = Form(default=None),
    chunk_size: int | None = Form(default=None),
    chunk_overlap: int | None = Form(default=None),
    process_sync: bool = Form(default=False),
    db: Session = Depends(get_db),
    embedder: BaseEmbedder = Depends(get_embedding_engine),
) -> UploadResponse:
    """Upload one or more documents (PDF, DOCX, TXT, MD) and trigger ingestion."""
    pipeline = DocumentIngestionPipeline(db, embedder=embedder)
    uploaded: list[DocumentOut] = []
    errors: list[dict[str, str]] = []

    for upload in files:
        filename = upload.filename or "unnamed"
        try:
            content = await upload.read()
            doc = pipeline.prepare_upload(
                filename=filename,
                content=content,
                collection_id=collection_id,
                chunk_strategy=chunk_strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if process_sync:
                doc = pipeline.process_document(doc.id)
            else:
                background_tasks.add_task(_run_background_ingestion, doc.id, embedder)
            uploaded.append(_to_doc_out(doc))
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (ValidationError, DuplicateDocumentError) as exc:
            errors.append({"filename": filename, "error": str(exc)})

    if not uploaded and errors:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=errors[0]["error"],
        )

    return UploadResponse(uploaded=uploaded, errors=errors)


@router.get("", response_model=list[DocumentOut])
def list_documents(
    collection_id: str | None = Query(default=None),
    search: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[DocumentOut]:
    """List documents with optional collection filter and filename search."""
    docs = DocumentRepository(db).list_documents(collection_id=collection_id, search=search)
    return [_to_doc_out(d) for d in docs]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, db: Session = Depends(get_db)) -> DocumentOut:
    """Get metadata and processing status for a single document."""
    doc = DocumentRepository(db).get(document_id)
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return _to_doc_out(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, db: Session = Depends(get_db)) -> Response:
    """Delete a document, its indexed chunks, and its stored file."""
    repo = DocumentRepository(db)
    try:
        doc = repo.delete(document_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    file_path = Path(doc.storage_path)
    if file_path.exists():
        file_path.unlink(missing_ok=True)

    ActivityRepository(db).log(
        "document_deleted",
        f"Deleted document '{doc.filename}'.",
        {"document_id": document_id},
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
