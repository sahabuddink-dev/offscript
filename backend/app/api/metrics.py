"""Observability metrics endpoint."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.core.metrics import MetricsCollector

router = APIRouter()


@router.get("", response_model=dict[str, Any])
@router.get("/", response_model=dict[str, Any])
def get_metrics() -> dict[str, Any]:
    """Return JSON operational metrics, stage timings, cost tracking, and cache stats."""
    return MetricsCollector.get_instance().get_snapshot()
