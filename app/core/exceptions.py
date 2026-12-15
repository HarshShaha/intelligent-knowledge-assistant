"""Domain-specific exceptions for Intelligent Knowledge Assistant."""


class IKAError(Exception):
    """Base exception for all application errors."""


class ValidationError(IKAError):
    """Raised when user input or uploaded file fails validation."""


class DuplicateDocumentError(IKAError):
    """Raised when an uploaded document matches an existing file hash in the collection."""


class DocumentExtractionError(IKAError):
    """Raised when document text extraction fails or yields empty content."""


class EmbeddingError(IKAError):
    """Raised when embedding generation fails or dimensions mismatch."""


class RetrievalError(IKAError):
    """Raised when vector or lexical retrieval fails."""


class LLMConfigurationError(IKAError):
    """Raised when LLM provider credentials or configuration are missing or invalid."""


class LLMProviderError(IKAError):
    """Raised when an LLM API call fails."""


class NotFoundError(IKAError):
    """Raised when a requested resource does not exist."""
