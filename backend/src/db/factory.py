"""Database factory."""

import logging

from src.config import get_settings
from src.db.interfaces.postgresql import PostgreSQLDatabase

logger = logging.getLogger(__name__)


def make_database() -> PostgreSQLDatabase:
    """Create database instance from settings."""
    settings = get_settings()
    db = PostgreSQLDatabase(
        database_url=settings.postgres_database_url,
        echo=settings.postgres_echo_sql,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
    )
    db.create_tables()
    return db
