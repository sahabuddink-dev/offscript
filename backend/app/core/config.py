"""Centralized runtime configuration for OffScript (single source of truth)."""
from __future__ import annotations

import os


def get_gemini_model() -> str:
    return (os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite").strip()


def get_answer_cache_ttl() -> int:
    return int(os.getenv("ANSWER_CACHE_TTL", "86400"))


def get_answer_cache_max_entries_per_user() -> int:
    return int(os.getenv("ANSWER_CACHE_MAX_ENTRIES_PER_USER", "200"))


def get_chunking_strategy() -> str:
    return (os.getenv("CHUNKING_STRATEGY") or "hierarchical_v3").strip()


def get_min_rerank_score() -> float:
    return float(os.getenv("MIN_RERANK_SCORE", "0.05"))


def get_rerank_max_candidates() -> int:
    return int(os.getenv("RERANK_MAX_CANDIDATES", "10"))


GEMINI_MODEL: str = get_gemini_model()
ANSWER_CACHE_TTL: int = get_answer_cache_ttl()
ANSWER_CACHE_MAX_ENTRIES_PER_USER: int = get_answer_cache_max_entries_per_user()
CHUNKING_STRATEGY: str = get_chunking_strategy()
MIN_RERANK_SCORE: float = get_min_rerank_score()
RERANK_MAX_CANDIDATES: int = get_rerank_max_candidates()
