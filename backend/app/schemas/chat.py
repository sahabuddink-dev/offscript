"""Pydantic schemas for Chat Sessions and Messages."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChatSessionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=255)


class ChatMessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    session_id: uuid.UUID
    role: str
    content: str
    retrieval_query: str | None = None
    original_query: str | None = None
    rewritten_query: str | None = None
    retrieved_chunks: list[dict[str, Any]] | None = None
    citations: list[dict[str, Any]] | None = None
    verification_status: str | None = None
    latencies: dict[str, float] | None = None
    token_usage: dict[str, Any] | None = None
    created_at: datetime

    @model_validator(mode="after")
    def _populate_query_debug_fields(self) -> "ChatMessageRead":
        usage = self.token_usage if isinstance(self.token_usage, dict) else {}
        if self.original_query is None and isinstance(usage.get("original_query"), str):
            self.original_query = usage["original_query"]
        if self.rewritten_query is None and isinstance(usage.get("rewritten_query"), str):
            self.rewritten_query = usage["rewritten_query"]
        return self


class ChatSessionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[ChatMessageRead] = Field(default_factory=list)


class ChatSessionListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ChatSessionListResponse(BaseModel):
    sessions: list[ChatSessionListItem]


class ChatMessageCreate(BaseModel):
    content: str = Field(..., min_length=1, description="User question or prompt")
    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        description="Optional filter restricting retrieval to specific document IDs",
    )
    top_k: int = Field(default=5, ge=1, le=20)
