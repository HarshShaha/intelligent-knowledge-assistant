"""Runtime settings view and safe update endpoints (secrets never exposed)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.api.schemas import RuntimeSettingsUpdate
from app.core.config import get_settings

router = APIRouter(prefix="/api/settings", tags=["Settings"])


@router.get("")
def get_runtime_settings() -> dict[str, object]:
    """Return non-sensitive runtime configuration."""
    return get_settings().safe_summary()


@router.patch("")
def update_runtime_settings(payload: RuntimeSettingsUpdate) -> dict[str, object]:
    """Update non-secret runtime defaults in memory for the active session."""
    settings = get_settings()
    updates = payload.model_dump(exclude_none=True)

    new_size = updates.get("default_chunk_size", settings.default_chunk_size)
    new_overlap = updates.get("default_chunk_overlap", settings.default_chunk_overlap)
    if new_overlap >= new_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="default_chunk_overlap must be strictly less than default_chunk_size.",
        )

    for key, val in updates.items():
        if key == "llm_model" and settings.llm_provider == "ollama" and "llm_provider" not in updates:
            settings.ollama_model = val
        elif key == "llm_model" and updates.get("llm_provider") == "ollama":
            settings.ollama_model = val
        else:
            setattr(settings, key, val)

    return settings.safe_summary()
