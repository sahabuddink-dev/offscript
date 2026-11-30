"""Observability metrics collector for OffScript."""
from __future__ import annotations

import os
import time
from typing import Any

from app.services.semantic_cache import get_semantic_cache


class MetricsCollector:
    """In-memory operational metrics collector for system monitoring and observability."""

    _instance: MetricsCollector | None = None

    def __init__(self):
        self.start_time = time.time()
        self.requests_total = 0
        self.requests_by_status: dict[int, int] = {}
        self.requests_by_path: dict[str, int] = {}

        # Stage timings
        self.retrieval_timings_ms: list[float] = []
        self.generation_timings_ms: list[float] = []

        # Token & cost tracking
        self.prompt_tokens_total = 0
        self.generation_tokens_total = 0

        # Document processing counts
        self.jobs_submitted = 0
        self.jobs_succeeded = 0
        self.jobs_failed = 0

    @classmethod
    def get_instance(cls) -> MetricsCollector:
        if cls._instance is None:
            cls._instance = MetricsCollector()
        return cls._instance

    def record_request(self, method: str, path: str, status_code: int, duration_ms: float) -> None:
        self.requests_total += 1
        self.requests_by_status[status_code] = self.requests_by_status.get(status_code, 0) + 1
        self.requests_by_path[path] = self.requests_by_path.get(path, 0) + 1

    def record_retrieval(self, latency_ms: float) -> None:
        if len(self.retrieval_timings_ms) > 1000:
            self.retrieval_timings_ms.pop(0)
        self.retrieval_timings_ms.append(latency_ms)

    def record_generation(self, latency_ms: float, prompt_tokens: int = 0, gen_tokens: int = 0) -> None:
        if len(self.generation_timings_ms) > 1000:
            self.generation_timings_ms.pop(0)
        self.generation_timings_ms.append(latency_ms)
        self.prompt_tokens_total += prompt_tokens
        self.generation_tokens_total += gen_tokens

    def record_job(self, status: str) -> None:
        if status == "submitted":
            self.jobs_submitted += 1
        elif status == "succeeded":
            self.jobs_succeeded += 1
        elif status == "failed":
            self.jobs_failed += 1

    def get_snapshot(self) -> dict[str, Any]:
        uptime_seconds = round(time.time() - self.start_time, 1)

        # Average stage latencies
        avg_retrieval_ms = (
            round(sum(self.retrieval_timings_ms) / len(self.retrieval_timings_ms), 2)
            if self.retrieval_timings_ms
            else 0.0
        )
        avg_generation_ms = (
            round(sum(self.generation_timings_ms) / len(self.generation_timings_ms), 2)
            if self.generation_timings_ms
            else 0.0
        )

        # Gemini 2.0 Flash pricing: $0.10/1M input tokens, $0.40/1M output tokens
        estimated_cost_usd = round(
            (self.prompt_tokens_total / 1_000_000) * 0.10
            + (self.generation_tokens_total / 1_000_000) * 0.40,
            6,
        )

        cache_stats = get_semantic_cache().get_metrics()

        return {
            "service": "offscript-api",
            "uptime_seconds": uptime_seconds,
            "requests": {
                "total": self.requests_total,
                "by_status": self.requests_by_status,
                "by_path": self.requests_by_path,
            },
            "document_processing_jobs": {
                "submitted": self.jobs_submitted,
                "succeeded": self.jobs_succeeded,
                "failed": self.jobs_failed,
            },
            "latencies_ms": {
                "avg_retrieval": avg_retrieval_ms,
                "avg_generation": avg_generation_ms,
            },
            "token_usage_and_cost": {
                "prompt_tokens_total": self.prompt_tokens_total,
                "generation_tokens_total": self.generation_tokens_total,
                "total_tokens": self.prompt_tokens_total + self.generation_tokens_total,
                "estimated_cost_usd": estimated_cost_usd,
            },
            "semantic_cache": cache_stats,
        }
