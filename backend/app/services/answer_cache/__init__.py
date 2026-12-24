"""Exact-match answer cache package for OffScript."""
from __future__ import annotations

import uuid

from app.services.answer_cache.cache import AnswerCache, CachedAnswer

_cache_instance: AnswerCache | None = None


def get_answer_cache() -> AnswerCache:
    """Return singleton AnswerCache instance."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = AnswerCache()
    return _cache_instance


def invalidate_document_cache(doc_id: uuid.UUID | str) -> int:
    """Invalidate all cache entries associated with the given document ID."""
    return get_answer_cache().invalidate_document(doc_id)


__all__ = [
    "AnswerCache",
    "CachedAnswer",
    "get_answer_cache",
    "invalidate_document_cache",
]
