"""Collection management REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.api.schemas import CollectionCreate, CollectionOut
from app.db.repositories import ActivityRepository, CollectionRepository
from app.db.session import get_db

router = APIRouter(prefix="/api/collections", tags=["Collections"])


@router.post("", response_model=CollectionOut, status_code=status.HTTP_201_CREATED)
def create_collection(payload: CollectionCreate, db: Session = Depends(get_db)) -> CollectionOut:
    """Create a new document collection."""
    repo = CollectionRepository(db)
    if repo.get_by_name(payload.name) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Collection '{payload.name}' already exists.",
        )
    col = repo.create(name=payload.name, description=payload.description)
    ActivityRepository(db).log(
        "collection_created",
        f"Created collection '{col.name}'.",
        {"collection_id": col.id},
    )
    return CollectionOut(
        id=col.id,
        name=col.name,
        description=col.description,
        document_count=0,
        created_at=col.created_at,
    )


@router.get("", response_model=list[CollectionOut])
def list_collections(db: Session = Depends(get_db)) -> list[CollectionOut]:
    """List all document collections with document counts."""
    rows = CollectionRepository(db).list_all()
    return [CollectionOut(**row) for row in rows]


@router.delete("/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_collection(collection_id: str, db: Session = Depends(get_db)) -> Response:
    """Delete a collection and its associated documents/chunks."""
    repo = CollectionRepository(db)
    col = repo.get(collection_id)
    if col is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found.")
    col_name = col.name
    repo.delete(collection_id)
    ActivityRepository(db).log(
        "collection_deleted",
        f"Deleted collection '{col_name}'.",
        {"collection_id": collection_id},
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
