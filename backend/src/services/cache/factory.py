"""Factory for CacheClient."""

import logging
from typing import Optional

from src.config import Settings
from src.services.cache.client import CacheClient

logger = logging.getLogger(__name__)


def make_cache_client(settings: Optional[Settings] = None) -> Optional[CacheClient]:
    """Create CacheClient instance from settings."""
    if settings is None:
        from src.config import get_settings
        settings = get_settings()

    try:
        return CacheClient(
            host=settings.redis.host,
            port=settings.redis.port,
            password=settings.redis.password,
            db=settings.redis.db,
            ttl_hours=settings.redis.ttl_hours,
        )
    except Exception as e:
        logger.warning(f"Failed to create cache client: {e}")
        return None
