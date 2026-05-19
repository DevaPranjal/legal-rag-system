"""Redis-based caching client for legal Q&A responses."""

import hashlib
import json
import logging
from typing import Any, Dict, Optional

import redis

logger = logging.getLogger(__name__)


class CacheClient:
    """Redis-based exact-match cache for legal Q&A."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        password: str = "",
        db: int = 0,
        ttl_hours: int = 6,
        decode_responses: bool = True,
    ):
        self.ttl_seconds = ttl_hours * 3600
        self._prefix = "legal_rag:"

        try:
            self._client = redis.Redis(
                host=host,
                port=port,
                password=password if password else None,
                db=db,
                decode_responses=decode_responses,
                socket_timeout=30,
                socket_connect_timeout=30,
            )
            # Test connection
            self._client.ping()
            logger.info(f"Redis cache connected at {host}:{port}")
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}")
            self._client = None

    def _make_key(self, query: str) -> str:
        """Generate cache key from query."""
        query_hash = hashlib.sha256(query.lower().strip().encode()).hexdigest()[:16]
        return f"{self._prefix}{query_hash}"

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        """Get cached response for a query."""
        if not self._client:
            return None

        try:
            key = self._make_key(query)
            cached = self._client.get(key)
            if cached:
                return json.loads(cached)
        except Exception as e:
            logger.error(f"Cache get failed: {e}")

        return None

    def set(self, query: str, response: Dict[str, Any]) -> bool:
        """Cache a response for a query."""
        if not self._client:
            return False

        try:
            key = self._make_key(query)
            self._client.setex(key, self.ttl_seconds, json.dumps(response, default=str))
            return True
        except Exception as e:
            logger.error(f"Cache set failed: {e}")
            return False

    def delete(self, query: str) -> bool:
        """Delete cached response."""
        if not self._client:
            return False

        try:
            key = self._make_key(query)
            self._client.delete(key)
            return True
        except Exception as e:
            logger.error(f"Cache delete failed: {e}")
            return False

    def health_check(self) -> bool:
        """Check Redis connectivity."""
        if not self._client:
            return False
        try:
            self._client.ping()
            return True
        except Exception:
            return False

    def clear_all(self) -> bool:
        """Clear all cached responses."""
        if not self._client:
            return False

        try:
            keys = self._client.keys(f"{self._prefix}*")
            if keys:
                self._client.delete(*keys)
            return True
        except Exception as e:
            logger.error(f"Cache clear failed: {e}")
            return False
