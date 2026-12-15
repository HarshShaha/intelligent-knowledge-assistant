"""Health check, dashboard stats, and recent activity endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.repositories import ActivityRepository
from app.db.session import get_db

router = APIRouter(tags=["Health & Dashboard"])


@router.get("/api/health")
def health_check(db: Session = Depends(get_db)) -> dict[str, object]:
    """Return service health, database status, LLM config status, and dashboard metrics."""
    settings = get_settings()
    db_ok = True
    db_error = None
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        db_ok = False
        db_error = str(exc)

    repo = ActivityRepository(db)
    stats = repo.stats() if db_ok else {}
    recent = [
        {
            "id": a.id,
            "event_type": a.event_type,
            "description": a.description,
            "metadata": a.metadata_json,
            "created_at": a.created_at.isoformat(),
        }
        for a in (repo.recent(limit=15) if db_ok else [])
    ]

    return {
        "status": "healthy" if db_ok else "degraded",
        "database_ok": db_ok,
        "database_backend": "postgresql+pgvector" if settings.is_postgres else "sqlite+local",
        "database_error": db_error,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.ollama_model if settings.llm_provider == "ollama" else settings.llm_model,
        "llm_ready": settings.llm_provider == "ollama" or settings.has_api_key,
        "stats": stats,
        "recent_activity": recent,
        "version": settings.app_version,
    }
