"""CLI helper to initialize database schema and default collection."""

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.init_db import init_database

if __name__ == "__main__":
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = get_logger(__name__)
    logger.info("Initializing database (%s)...", "PostgreSQL" if settings.is_postgres else "SQLite")
    init_database()
    logger.info("Database initialization complete.")
