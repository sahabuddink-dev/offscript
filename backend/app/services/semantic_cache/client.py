"""Redis client manager for semantic caching."""
from __future__ import annotations

import logging
import os
import time
from typing import Any

import redis

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

_pool: redis.ConnectionPool | None = None
_client: redis.Redis | None = None
_last_attempt_time: float = 0.0
_RECONNECT_INTERVAL: float = 30.0


def get_redis_pool() -> redis.ConnectionPool:
    global _pool
    if _pool is None:
        _pool = redis.ConnectionPool.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
            retry_on_timeout=True,
        )
    return _pool


def get_redis_client() -> redis.Redis | None:
    """Return configured Redis client, or None if Redis is unreachable."""
    global _client, _last_attempt_time
    if _client is not None:
        return _client

    now = time.time()
    if now - _last_attempt_time < _RECONNECT_INTERVAL:
        return None
    _last_attempt_time = now

    try:
        pool = get_redis_pool()
        client = redis.Redis(connection_pool=pool)
        client.ping()
        _client = client
        return _client
    except (redis.ConnectionError, redis.TimeoutError, OSError) as err:
        logger.warning("Redis is unreachable (%s); semantic cache will operate in fail-open mode", err)
        return None


def reset_redis_client() -> None:
    """Reset cached singleton client (useful for testing or reconnects)."""
    global _pool, _client
    if _client:
        try:
            _client.close()
        except Exception:
            pass
    _client = None
    _pool = None
