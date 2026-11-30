"""Pydantic schemas for the retrieval API."""
from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field, field_validator


class RetrievalRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query string")
    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        description="Restrict search to these document IDs. If omitted, all accessible documents are searched.",
    )
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum number of results to return")

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query must not be blank.")
        return v.strip()


class ChunkCitation(BaseModel):
    chunk_id: uuid.UUID
    doc_id: uuid.UUID
    document_filename: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section_path: str | None = None
    content_type: str | None = None


class RetrievalResultItem(BaseModel):
    chunk_id: uuid.UUID
    doc_id: uuid.UUID
    score: float
    text: str
    document_filename: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section_path: str | None = None
    content_type: str | None = None
    rerank_score: float | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class StageLatencies(BaseModel):
    embed_ms: float = 0.0
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    db_fetch_ms: float = 0.0
    total_ms: float = 0.0


class RetrievalResponse(BaseModel):
    query: str
    total_candidates: int
    results: list[RetrievalResultItem]
    latencies: StageLatencies
