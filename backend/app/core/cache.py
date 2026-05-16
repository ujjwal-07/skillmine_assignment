"""
In-memory LRU cache with optional Redis backend.
Caches expensive operations: embeddings, LLM calls, web search results.
"""
import hashlib
import json
import time
from functools import lru_cache
from typing import Any, Optional

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Simple in-memory LRU cache entries: { key: (value, expires_at) }
_memory_cache: dict[str, tuple[Any, float]] = {}
_MAX_MEMORY_ENTRIES = 256


def _make_key(prefix: str, data: Any) -> str:
    raw = json.dumps(data, sort_keys=True, default=str)
    return f"{prefix}:{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


def cache_get(prefix: str, data: Any) -> Optional[Any]:
    key = _make_key(prefix, data)
    entry = _memory_cache.get(key)
    if entry:
        value, expires_at = entry
        if time.time() < expires_at:
            logger.debug("cache_hit", key=key)
            return value
        del _memory_cache[key]
    return None


def cache_set(prefix: str, data: Any, value: Any, ttl_seconds: int = 3600) -> None:
    key = _make_key(prefix, data)
    # Evict oldest entries if full
    if len(_memory_cache) >= _MAX_MEMORY_ENTRIES:
        oldest_key = min(_memory_cache, key=lambda k: _memory_cache[k][1])
        del _memory_cache[oldest_key]
    _memory_cache[key] = (value, time.time() + ttl_seconds)
    logger.debug("cache_set", key=key, ttl=ttl_seconds)


@lru_cache(maxsize=1)
def get_redis_client():
    """Lazy Redis connection — falls back gracefully if Redis is unavailable."""
    if not settings.REDIS_URL:
        return None
    try:
        import redis
        client = redis.from_url(settings.REDIS_URL, decode_responses=True)
        client.ping()
        logger.info("redis_connected", url=settings.REDIS_URL)
        return client
    except Exception as e:
        logger.warning("redis_unavailable", reason=str(e), fallback="in-memory LRU")
        return None
