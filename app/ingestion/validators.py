"""File validation, filename sanitization, and SHA-256 hashing."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from app.core.exceptions import ValidationError

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md"})
_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")


def sanitize_filename(filename: str) -> str:
    """Strip directory components and neutralize unsafe characters in a filename."""
    base = Path(filename).name.strip()
    if not base:
        raise ValidationError("Filename cannot be empty.")
    cleaned = _UNSAFE_FILENAME_CHARS.sub("_", base)
    cleaned = cleaned.lstrip(".")
    if not cleaned:
        raise ValidationError("Filename contains no valid characters.")
    return cleaned[:200]


def validate_file_extension(filename: str) -> str:
    """Validate and return normalized file extension (without leading dot)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValidationError(
            f"Unsupported file format '{ext or 'unknown'}'. Allowed formats: {allowed}."
        )
    return ext.lstrip(".")


def validate_file_size(content: bytes, max_size_bytes: int) -> None:
    """Validate that uploaded content is non-empty and within size limits."""
    if not content:
        raise ValidationError("Uploaded file is empty (0 bytes).")
    if len(content) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise ValidationError(
            f"File size ({len(content)} bytes) exceeds maximum limit of {max_mb:.1f} MB."
        )


def compute_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest for duplicate detection."""
    return hashlib.sha256(content).hexdigest()
