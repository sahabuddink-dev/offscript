"""Centralized runtime configuration for OffScript (single source of truth)."""
from __future__ import annotations

import os


def get_gemini_model() -> str:
    return (os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite").strip()


def get_semantic_cache_threshold() -> float:
    return float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.86"))


def get_semantic_cache_ttl() -> int:
    return int(os.getenv("SEMANTIC_CACHE_TTL", str(3600 * 24)))


def get_semantic_cache_max_entries_per_user() -> int:
    return int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES_PER_USER", "200"))


def get_chunking_strategy() -> str:
    return (os.getenv("CHUNKING_STRATEGY") or "hierarchical_v3").strip()


def get_min_rerank_score() -> float:
    return float(os.getenv("MIN_RERANK_SCORE", "0.05"))


def get_rerank_max_candidates() -> int:
    return int(os.getenv("RERANK_MAX_CANDIDATES", "10"))


GEMINI_MODEL: str = get_gemini_model()
SEMANTIC_CACHE_THRESHOLD: float = get_semantic_cache_threshold()
SEMANTIC_CACHE_TTL: int = get_semantic_cache_ttl()
SEMANTIC_CACHE_MAX_ENTRIES_PER_USER: int = get_semantic_cache_max_entries_per_user()
CHUNKING_STRATEGY: str = get_chunking_strategy()
MIN_RERANK_SCORE: float = get_min_rerank_score()
RERANK_MAX_CANDIDATES: int = get_rerank_max_candidates()
