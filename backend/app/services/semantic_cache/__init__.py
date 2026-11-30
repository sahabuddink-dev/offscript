"""Semantic cache package for OffScript."""
from __future__ import annotations

import uuid

from app.services.semantic_cache.cache import CachedAnswer, SemanticCache

_cache_instance: SemanticCache | None = None


def get_semantic_cache() -> SemanticCache:
    """Return singleton SemanticCache instance."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = SemanticCache()
    return _cache_instance


def invalidate_document_cache(doc_id: uuid.UUID | str) -> int:
    """Invalidate all cache entries associated with the given document ID."""
    return get_semantic_cache().invalidate_document(doc_id)


__all__ = [
    "CachedAnswer",
    "SemanticCache",
    "get_semantic_cache",
    "invalidate_document_cache",
]
