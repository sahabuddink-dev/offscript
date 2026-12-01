"""Semantic Cache service using Redis, BGE embeddings, and permission-aware invalidation."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

import redis
from sqlalchemy.orm import Session

from app.core.config import (
    CHUNKING_STRATEGY,
    SEMANTIC_CACHE_MAX_ENTRIES_PER_USER,
    SEMANTIC_CACHE_THRESHOLD,
    SEMANTIC_CACHE_TTL,
)
from app.models.document import Document
from app.services.embeddings.bge import BGEEmbedder
from app.services.semantic_cache.client import get_redis_client
from app.services.semantic_cache.normalizer import (
    normalize_query,
    queries_have_entity_number_mismatch,
)

logger = logging.getLogger(__name__)

DEFAULT_SIMILARITY_THRESHOLD = SEMANTIC_CACHE_THRESHOLD
DEFAULT_CACHE_TTL = SEMANTIC_CACHE_TTL
DEFAULT_MAX_ENTRIES_PER_USER = SEMANTIC_CACHE_MAX_ENTRIES_PER_USER
DEFAULT_CHUNKING_STRATEGY = CHUNKING_STRATEGY


@dataclass
class CachedAnswer:
    answer: str
    citations: list[dict[str, Any]]
    verification_status: str
    referenced_doc_ids: list[str]
    referenced_doc_versions: dict[str, int]
    cache_type: str  # "exact" | "semantic"
    similarity: float
    latency_ms: float
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": self.citations,
            "verification_status": self.verification_status,
            "referenced_doc_ids": self.referenced_doc_ids,
            "referenced_doc_versions": self.referenced_doc_versions,
            "cache_type": self.cache_type,
            "similarity": self.similarity,
            "latency_ms": self.latency_ms,
            "created_at": self.created_at,
        }


class SemanticCache:
    """Enterprise semantic cache for LLM answers with strict user isolation,

    reverse document invalidation, and near-miss entity/numerical guardrails.
    """

    def __init__(
        self,
        redis_client: redis.Redis | None = None,
        embedder: BGEEmbedder | None = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        default_ttl: int = DEFAULT_CACHE_TTL,
        max_entries_per_user: int = DEFAULT_MAX_ENTRIES_PER_USER,
        chunk_strategy: str = DEFAULT_CHUNKING_STRATEGY,
    ):
        self._redis = redis_client
        self._embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.default_ttl = default_ttl
        self.max_entries_per_user = max(1, max_entries_per_user)
        self.chunk_strategy = chunk_strategy

        # In-memory fallback if Redis is unreachable
        self._memory_cache: dict[str, dict[str, Any]] = {}
        self._memory_exact: dict[str, str] = {}
        self._memory_user_keys: dict[str, set[str]] = {}
        self._memory_user_lru: dict[str, dict[str, float]] = {}
        self._memory_doc_keys: dict[str, set[str]] = {}

        # Local metrics counters
        self.metrics = {
            "hits": 0,
            "exact_hits": 0,
            "semantic_hits": 0,
            "misses": 0,
            "invalidations": 0,
            "latency_savings_ms": 0.0,
        }

    def _get_redis(self) -> redis.Redis | None:
        if self._redis is not None:
            return self._redis
        self._redis = get_redis_client()
        return self._redis

    def _get_embedder(self) -> BGEEmbedder:
        if self._embedder is None:
            self._embedder = BGEEmbedder()
        return self._embedder

    def _hash_normalized(self, normalized_query: str) -> str:
        return hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()

    def get(
        self,
        query: str,
        user_id: uuid.UUID,
        allowed_doc_ids: list[uuid.UUID] | set[uuid.UUID] | None = None,
        db: Session | None = None,
    ) -> CachedAnswer | None:
        """Retrieve answer from cache if an exact or semantic match exists

        and all referenced documents are still accessible with matching versions.
        """
        t_start = time.perf_counter()
        norm_query = normalize_query(query)
        if not norm_query:
            return None

        user_id_str = str(user_id)
        norm_hash = self._hash_normalized(norm_query)
        exact_key = f"cache:exact:{user_id_str}:{self.chunk_strategy}:{norm_hash}"
        client = self._get_redis()

        allowed_set = (
            {str(d) for d in allowed_doc_ids} if allowed_doc_ids is not None else None
        )

        # -------------------------------------------------------------
        # 1. Exact Match Check
        # -------------------------------------------------------------
        entry_id = None
        if client:
            try:
                entry_id = client.get(exact_key)
            except Exception as e:
                logger.warning("Redis exact cache get failed: %s", e)
        else:
            entry_id = self._memory_exact.get(exact_key)

        if entry_id:
            entry = self._load_entry(entry_id)
            if entry and self._validate_entry(entry, allowed_set, db):
                self._touch_lru(user_id_str, entry_id)
                latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                self.metrics["hits"] += 1
                self.metrics["exact_hits"] += 1
                self.metrics["latency_savings_ms"] += 1200.0  # Estimated ~1.2s saved
                return CachedAnswer(
                    answer=entry["answer"],
                    citations=entry.get("citations", []),
                    verification_status=entry.get("verification_status", "verified"),
                    referenced_doc_ids=entry.get("referenced_doc_ids", []),
                    referenced_doc_versions=entry.get("referenced_doc_versions", {}),
                    cache_type="exact",
                    similarity=1.0,
                    latency_ms=latency_ms,
                    created_at=entry.get("created_at", time.time()),
                )

        # -------------------------------------------------------------
        # 2. Semantic Match Check
        # -------------------------------------------------------------
        query_vec: list[float] | None = None
        candidate_entry_ids = self._get_user_candidate_ids(user_id_str)

        if candidate_entry_ids:
            try:
                embed_res = self._get_embedder().embed_passages([query])[0]
                query_vec = embed_res.vector
            except Exception as e:
                logger.warning("Failed to generate query embedding for cache: %s", e)
                query_vec = None

        if query_vec and candidate_entry_ids:
            best_entry: dict[str, Any] | None = None
            best_sim = -1.0

            for cand_id in candidate_entry_ids:
                cand_entry = self._load_entry(cand_id)
                if not cand_entry:
                    continue

                cand_vec = cand_entry.get("embedding")
                if not cand_vec or len(cand_vec) != len(query_vec):
                    continue

                # Cosine similarity between normalized vectors = dot product
                sim = sum(a * b for a, b in zip(query_vec, cand_vec))

                if sim > best_sim:
                    best_sim = sim
                    best_entry = cand_entry

            if best_entry and best_sim >= self.similarity_threshold:
                # Near-miss safety: verify queries do not have conflicting years, quarters, numbers, or entities
                cand_query = best_entry.get("query", "")
                if not queries_have_entity_number_mismatch(query, cand_query):
                    if self._validate_entry(best_entry, allowed_set, db):
                        self._touch_lru(user_id_str, best_entry.get("entry_id", ""))
                        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                        self.metrics["hits"] += 1
                        self.metrics["semantic_hits"] += 1
                        self.metrics["latency_savings_ms"] += 1200.0
                        return CachedAnswer(
                            answer=best_entry["answer"],
                            citations=best_entry.get("citations", []),
                            verification_status=best_entry.get("verification_status", "verified"),
                            referenced_doc_ids=best_entry.get("referenced_doc_ids", []),
                            referenced_doc_versions=best_entry.get("referenced_doc_versions", {}),
                            cache_type="semantic",
                            similarity=round(best_sim, 4),
                            latency_ms=latency_ms,
                            created_at=best_entry.get("created_at", time.time()),
                        )

        self.metrics["misses"] += 1
        return None

    def set(
        self,
        query: str,
        user_id: uuid.UUID,
        answer: str,
        citations: list[dict[str, Any]],
        referenced_doc_ids: list[uuid.UUID] | list[str],
        doc_versions: dict[str, int] | dict[uuid.UUID, int] | None = None,
        verification_status: str = "verified",
        ttl: int | None = None,
    ) -> str:
        """Store an answer and its citations into semantic cache with reverse doc indexing."""
        norm_query = normalize_query(query)
        user_id_str = str(user_id)
        effective_ttl = ttl or self.default_ttl
        entry_id = str(uuid.uuid4())

        # Generate embedding vector for query
        query_vec: list[float] = []
        try:
            embed_res = self._get_embedder().embed_passages([query])[0]
            query_vec = embed_res.vector
        except Exception as e:
            logger.warning("Could not compute embedding vector for cache set: %s", e)

        doc_ids_str = [str(d) for d in referenced_doc_ids]
        versions_str = {str(k): int(v) for k, v in (doc_versions or {}).items()}

        entry_data = {
            "entry_id": entry_id,
            "user_id": user_id_str,
            "chunk_strategy": self.chunk_strategy,
            "query": query,
            "normalized_query": norm_query,
            "embedding": query_vec,
            "answer": answer,
            "citations": citations,
            "verification_status": verification_status,
            "referenced_doc_ids": doc_ids_str,
            "referenced_doc_versions": versions_str,
            "created_at": time.time(),
        }

        client = self._get_redis()
        norm_hash = self._hash_normalized(norm_query)
        exact_key = f"cache:exact:{user_id_str}:{self.chunk_strategy}:{norm_hash}"
        entry_key = f"cache:entry:{entry_id}"
        user_set_key = f"cache:user:{user_id_str}:keys"
        user_lru_key = f"cache:user:{user_id_str}:lru"

        if client:
            try:
                now_ts = time.time()
                pipe = client.pipeline()
                pipe.set(entry_key, json.dumps(entry_data), ex=effective_ttl)
                pipe.set(exact_key, entry_id, ex=effective_ttl)
                pipe.sadd(user_set_key, entry_id)
                pipe.expire(user_set_key, effective_ttl * 2)
                pipe.zadd(user_lru_key, {entry_id: now_ts})
                pipe.expire(user_lru_key, effective_ttl * 2)

                # Reverse indexing: doc_id -> cache_entry_ids
                for doc_id in doc_ids_str:
                    doc_set_key = f"cache:doc:{doc_id}:keys"
                    pipe.sadd(doc_set_key, entry_id)
                    pipe.expire(doc_set_key, effective_ttl * 2)

                pipe.execute()
                self._evict_lru_if_needed(user_id_str)
                return entry_id
            except Exception as e:
                logger.warning("Failed to store cache entry in Redis: %s", e)

        # Fallback in-memory
        self._memory_cache[entry_id] = entry_data
        self._memory_exact[exact_key] = entry_id
        if user_id_str not in self._memory_user_keys:
            self._memory_user_keys[user_id_str] = set()
        self._memory_user_keys[user_id_str].add(entry_id)
        self._memory_user_lru.setdefault(user_id_str, {})[entry_id] = time.time()

        for doc_id in doc_ids_str:
            if doc_id not in self._memory_doc_keys:
                self._memory_doc_keys[doc_id] = set()
            self._memory_doc_keys[doc_id].add(entry_id)

        self._evict_lru_if_needed(user_id_str)
        return entry_id

    def invalidate_document(self, doc_id: uuid.UUID | str) -> int:
        """Invalidate all cache entries referencing this document ID (e.g., on update or delete)."""
        doc_id_str = str(doc_id)
        doc_set_key = f"cache:doc:{doc_id_str}:keys"
        client = self._get_redis()
        invalidated_count = 0

        entry_ids: set[str] = set()
        if client:
            try:
                members = client.smembers(doc_set_key)
                entry_ids = set(members) if members else set()
            except Exception as e:
                logger.warning("Redis fetch doc cache keys failed: %s", e)
        else:
            entry_ids = self._memory_doc_keys.get(doc_id_str, set()).copy()

        for entry_id in entry_ids:
            self._delete_entry(entry_id)
            invalidated_count += 1

        if client:
            try:
                client.delete(doc_set_key)
            except Exception:
                pass
        else:
            self._memory_doc_keys.pop(doc_id_str, None)

        self.metrics["invalidations"] += invalidated_count
        logger.info("Invalidated %d cache entries for document %s", invalidated_count, doc_id_str)
        return invalidated_count

    def invalidate_user(self, user_id: uuid.UUID | str) -> int:
        """Invalidate all cache entries for a specific user."""
        user_id_str = str(user_id)
        user_set_key = f"cache:user:{user_id_str}:keys"
        client = self._get_redis()
        entry_ids: set[str] = set()

        if client:
            try:
                members = client.smembers(user_set_key)
                entry_ids = set(members) if members else set()
            except Exception:
                pass
        else:
            entry_ids = self._memory_user_keys.get(user_id_str, set()).copy()

        for entry_id in entry_ids:
            self._delete_entry(entry_id)

        if client:
            try:
                client.delete(user_set_key, f"cache:user:{user_id_str}:lru")
            except Exception:
                pass
        else:
            self._memory_user_keys.pop(user_id_str, None)
            self._memory_user_lru.pop(user_id_str, None)

        return len(entry_ids)

    def _delete_entry(self, entry_id: str) -> None:
        entry = self._load_entry(entry_id)
        client = self._get_redis()

        if entry:
            user_id_str = entry.get("user_id", "")
            norm_query = entry.get("normalized_query", "")
            strategy = entry.get("chunk_strategy", self.chunk_strategy)
            norm_hash = self._hash_normalized(norm_query)
            exact_key = f"cache:exact:{user_id_str}:{strategy}:{norm_hash}"
            entry_key = f"cache:entry:{entry_id}"
            user_set_key = f"cache:user:{user_id_str}:keys"
            user_lru_key = f"cache:user:{user_id_str}:lru"

            ref_doc_ids = entry.get("referenced_doc_ids", [])

            if client:
                try:
                    pipe = client.pipeline()
                    pipe.delete(entry_key)
                    pipe.delete(exact_key)
                    pipe.srem(user_set_key, entry_id)
                    pipe.zrem(user_lru_key, entry_id)
                    for doc_id_str in ref_doc_ids:
                        pipe.srem(f"cache:doc:{doc_id_str}:keys", entry_id)
                    pipe.execute()
                except Exception:
                    pass
            else:
                self._memory_cache.pop(entry_id, None)
                self._memory_exact.pop(exact_key, None)
                if user_id_str in self._memory_user_keys:
                    self._memory_user_keys[user_id_str].discard(entry_id)
                if user_id_str in self._memory_user_lru:
                    self._memory_user_lru[user_id_str].pop(entry_id, None)
                for doc_id_str in ref_doc_ids:
                    if doc_id_str in self._memory_doc_keys:
                        self._memory_doc_keys[doc_id_str].discard(entry_id)
        else:
            if client:
                try:
                    client.delete(f"cache:entry:{entry_id}")
                except Exception:
                    pass
            self._memory_cache.pop(entry_id, None)

    def _load_entry(self, entry_id: str) -> dict[str, Any] | None:
        client = self._get_redis()
        if client:
            try:
                raw = client.get(f"cache:entry:{entry_id}")
                return json.loads(raw) if raw else None
            except Exception:
                return None
        return self._memory_cache.get(entry_id)

    def _get_user_candidate_ids(self, user_id_str: str) -> list[str]:
        client = self._get_redis()
        if client:
            try:
                members = client.smembers(f"cache:user:{user_id_str}:keys")
                return list(members) if members else []
            except Exception:
                return []
        return list(self._memory_user_keys.get(user_id_str, []))

    def _touch_lru(self, user_id_str: str, entry_id: str) -> None:
        client = self._get_redis()
        now_ts = time.time()
        if client:
            try:
                client.zadd(f"cache:user:{user_id_str}:lru", {entry_id: now_ts})
            except Exception:
                pass
        else:
            self._memory_user_lru.setdefault(user_id_str, {})[entry_id] = now_ts

    def _evict_lru_if_needed(self, user_id_str: str) -> int:
        """Cap per-user cache entries to max_entries_per_user using LRU eviction."""
        client = self._get_redis()
        evicted = 0
        if client:
            try:
                lru_key = f"cache:user:{user_id_str}:lru"
                total = int(client.zcard(lru_key) or 0)
                if total > self.max_entries_per_user:
                    excess = total - self.max_entries_per_user
                    oldest = client.zrange(lru_key, 0, excess - 1)
                    for old_id in oldest:
                        self._delete_entry(old_id)
                        evicted += 1
            except Exception:
                pass
        else:
            user_lru = self._memory_user_lru.get(user_id_str, {})
            if len(user_lru) > self.max_entries_per_user:
                excess = len(user_lru) - self.max_entries_per_user
                oldest_ids = [
                    eid
                    for eid, _ in sorted(user_lru.items(), key=lambda kv: kv[1])[:excess]
                ]
                for old_id in oldest_ids:
                    self._delete_entry(old_id)
                    evicted += 1
        return evicted

    def _validate_entry(
        self,
        entry: dict[str, Any],
        allowed_doc_ids: set[str] | None,
        db: Session | None,
    ) -> bool:
        """Validate chunk strategy, document access permissions, and document versions."""
        if entry.get("chunk_strategy") and entry.get("chunk_strategy") != self.chunk_strategy:
            return False

        ref_doc_ids = entry.get("referenced_doc_ids", [])

        # 1. Access permissions: all referenced doc IDs must be in current allowed_doc_ids
        if allowed_doc_ids is not None:
            for doc_id in ref_doc_ids:
                if doc_id not in allowed_doc_ids:
                    return False

        # 2. Document versions check if db session is provided
        if db is not None and ref_doc_ids:
            doc_versions = entry.get("referenced_doc_versions", {})
            for doc_id_str, expected_ver in doc_versions.items():
                try:
                    doc_uuid = uuid.UUID(doc_id_str)
                    doc = db.get(Document, doc_uuid)
                    if doc is None or doc.status == "deleted":
                        return False
                    if doc.version != expected_ver:
                        return False
                except Exception:
                    return False

        return True

    def reset_metrics(self) -> None:
        """Reset internal metrics counters."""
        self.metrics = {
            "hits": 0,
            "exact_hits": 0,
            "semantic_hits": 0,
            "misses": 0,
            "invalidations": 0,
            "latency_savings_ms": 0.0,
        }

    def get_metrics(self, user_id: uuid.UUID | str | None = None) -> dict[str, Any]:
        """Return cache performance statistics.

        If user_id is provided, total_cached_entries reflects that user's entries.
        """
        total_queries = self.metrics["hits"] + self.metrics["misses"]
        hit_ratio = round((self.metrics["hits"] / total_queries), 4) if total_queries > 0 else 0.0

        client = self._get_redis()
        total_entries = 0
        if user_id is not None:
            user_id_str = str(user_id)
            if client:
                try:
                    total_entries = client.scard(f"cache:user:{user_id_str}:keys")
                except Exception:
                    total_entries = len(self._memory_user_keys.get(user_id_str, set()))
            else:
                total_entries = len(self._memory_user_keys.get(user_id_str, set()))
        else:
            if client:
                try:
                    # Count entry keys
                    keys = client.keys("cache:entry:*")
                    total_entries = len(keys)
                except Exception:
                    total_entries = len(self._memory_cache)
            else:
                total_entries = len(self._memory_cache)

        return {
            "total_requests": total_queries,
            "hits": self.metrics["hits"],
            "exact_hits": self.metrics["exact_hits"],
            "semantic_hits": self.metrics["semantic_hits"],
            "misses": self.metrics["misses"],
            "invalidations": self.metrics["invalidations"],
            "hit_ratio": hit_ratio,
            "total_cached_entries": total_entries,
            "estimated_latency_savings_ms": self.metrics["latency_savings_ms"],
        }
