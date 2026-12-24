"""Chat API: Sessions, persistent history, and grounded generation."""
from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.database.connection import get_db
from app.models.chat import ChatMessage, ChatSession
from app.models.user import User
from app.schemas.chat import (
    ChatMessageCreate,
    ChatMessageRead,
    ChatSessionCreate,
    ChatSessionListItem,
    ChatSessionListResponse,
    ChatSessionRead,
)
from app.services.citations import verify_claims_against_citations
from app.services.generation import GeminiGenerator
from app.services.permissions import accessible_doc_ids, filter_to_accessible
from app.services.retrieval.hybrid import HybridRetriever, get_retriever
from app.services.answer_cache import get_answer_cache

logger = logging.getLogger(__name__)
router = APIRouter()

_generator: GeminiGenerator | None = None


def _get_retriever() -> HybridRetriever:
    return get_retriever()


def _get_generator() -> GeminiGenerator:
    global _generator
    if _generator is None:
        _generator = GeminiGenerator()
    return _generator


def _get_user_session(db: Session, session_id: uuid.UUID, user_id: uuid.UUID) -> ChatSession:
    """Fetch session ensuring per-user isolation."""
    session = db.get(ChatSession, session_id)
    if session is None or session.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    return session


@router.post("/sessions", response_model=ChatSessionRead, status_code=status.HTTP_201_CREATED)
def create_session(
    body: ChatSessionCreate | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatSessionRead:
    title = (body.title.strip() if body and body.title and body.title.strip() else "New Conversation")
    session = ChatSession(
        id=uuid.uuid4(),
        user_id=current_user.id,
        title=title,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return ChatSessionRead.model_validate(session)


@router.get("/sessions", response_model=ChatSessionListResponse)
def list_sessions(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatSessionListResponse:
    # Query sessions belonging exclusively to current user with message count
    stmt = (
        select(
            ChatSession,
            func.count(ChatMessage.id).label("message_count"),
        )
        .outerjoin(ChatMessage, ChatMessage.session_id == ChatSession.id)
        .where(ChatSession.user_id == current_user.id)
        .group_by(ChatSession.id)
        .order_by(ChatSession.updated_at.desc())
    )
    rows = db.execute(stmt).all()

    items = []
    for s, count in rows:
        items.append(
            ChatSessionListItem(
                id=s.id,
                title=s.title,
                created_at=s.created_at,
                updated_at=s.updated_at,
                message_count=count,
            )
        )
    return ChatSessionListResponse(sessions=items)


@router.get("/sessions/{session_id}", response_model=ChatSessionRead)
def get_session(
    session_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatSessionRead:
    session = _get_user_session(db, session_id, current_user.id)
    return ChatSessionRead.model_validate(session)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(
    session_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    session = _get_user_session(db, session_id, current_user.id)
    db.delete(session)
    db.commit()


@router.post("/sessions/{session_id}/messages", response_model=ChatMessageRead)
def post_message(
    session_id: uuid.UUID,
    body: ChatMessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatMessageRead:
    """Submit a question, run retrieval -> generation -> citation verification, and save."""
    total_start = time.perf_counter()
    session = _get_user_session(db, session_id, current_user.id)

    # 1. Save user message
    user_msg = ChatMessage(
        id=uuid.uuid4(),
        session_id=session.id,
        role="user",
        content=body.content.strip(),
    )
    db.add(user_msg)
    db.flush()

    # Update session title if first user message
    if session.title == "New Conversation":
        session.title = body.content.strip()[:60]

    # 2. Resolve accessible document IDs
    if body.document_ids is not None:
        allowed = filter_to_accessible(db, current_user.id, body.document_ids)
    else:
        allowed = list(accessible_doc_ids(db, current_user.id))

    # 2.5 Exact-match Answer Cache Lookup
    cache = get_answer_cache()
    cached = cache.get(body.content.strip(), current_user.id, allowed_doc_ids=allowed, db=db)
    if cached is not None:
        latencies = {
            "retrieval_ms": 0.0,
            "generation_ms": 0.0,
            "total_ms": cached.latency_ms,
        }
        assistant_msg = ChatMessage(
            id=uuid.uuid4(),
            session_id=session.id,
            role="assistant",
            content=cached.answer,
            retrieval_query=body.content.strip(),
            retrieved_chunks=[],
            citations=cached.citations,
            verification_status=f"cached ({cached.cache_type})",
            latencies=latencies,
            token_usage={"model": "semantic-cache", "tokens_saved": 250},
        )
        db.add(assistant_msg)
        db.commit()
        db.refresh(assistant_msg)
        return ChatMessageRead.model_validate(assistant_msg)

    # 3. Conversation-aware query rewriting & multi-query retrieval
    generator = _get_generator()
    history = [
        {"role": m.role, "content": m.content}
        for m in session.messages[-6:]
    ]
    original_query = body.content.strip()
    rewritten_query = generator.rewrite_query(original_query, history)
    did_rewrite = rewritten_query.lower() != original_query.lower()
    retrieval_query = rewritten_query

    retriever = _get_retriever()
    retrieved_chunks_json: list[dict[str, Any]] = []
    latencies: dict[str, float] = {}

    if allowed:
        try:
            retrieval_res: HybridRetrievalResponse = retriever.retrieve(
                db,
                original_query,
                extra_queries=[rewritten_query] if did_rewrite else None,
                allowed_document_ids=allowed,
                top_k=body.top_k,
            )
            latencies["retrieval_ms"] = retrieval_res.latencies.total_ms
            for r in retrieval_res.results:
                retrieved_chunks_json.append({
                    "chunk_id": str(r.chunk_id),
                    "doc_id": str(r.doc_id),
                    "document_filename": r.document_filename or "Document",
                    "text": r.text,
                    "page_start": r.page_start,
                    "page_end": r.page_end,
                    "section_path": r.section_path,
                    "content_type": r.content_type,
                    "score": r.score,
                    "element_ids": [str(e) for e in (r.element_ids or [])],
                    "parent_text": getattr(r, "parent_text", None),
                })
        except Exception as e:
            logger.warning("Retrieval failed in chat: %s", e)
            latencies["retrieval_ms"] = 0.0
    else:
        latencies["retrieval_ms"] = 0.0

    # 4. Generate answer
    # 4. Generate grounded answer (skips Gemini if no chunks passed min_rerank_score)
    gen_res = generator.generate(
        body.content.strip(),
        retrieved_chunks_json,
        conversation_history=history,
    )
    latencies["generation_ms"] = gen_res.latency_ms

    # 5. Verify citations and claims
    t_cite = time.perf_counter()
    verification = verify_claims_against_citations(
        gen_res.claims,
        retrieved_chunks_json,
    )
    latencies["citation_verification_ms"] = round((time.perf_counter() - t_cite) * 1000.0, 2)
    latencies["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 2)

    citations_json = [c.to_dict() for c in verification.all_citations]
    overall_status = (
        "degraded"
        if gen_res.degraded_mode
        else ("insufficient_evidence" if gen_res.is_refusal else verification.overall_status)
    )
    token_usage_meta: dict[str, Any] = {
        "model": gen_res.model,
        "original_query": original_query,
        "rewritten_query": rewritten_query if did_rewrite else None,
    }
    if gen_res.degraded_mode:
        token_usage_meta["degraded_mode"] = True
        token_usage_meta["error_message"] = gen_res.error_message

    # 6. Save assistant message
    assistant_msg = ChatMessage(
        id=uuid.uuid4(),
        session_id=session.id,
        role="assistant",
        content=gen_res.answer,
        retrieval_query=retrieval_query,
        retrieved_chunks=retrieved_chunks_json,
        citations=citations_json,
        verification_status=overall_status,
        latencies=latencies,
        token_usage=token_usage_meta,
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)

    # Populate semantic cache (only when not degraded)
    if not gen_res.degraded_mode:
        try:
            ref_doc_ids = list({r["doc_id"] for r in retrieved_chunks_json if r.get("doc_id")})
            cache.set(
                query=body.content.strip(),
                user_id=current_user.id,
                answer=gen_res.answer,
                citations=citations_json,
                referenced_doc_ids=ref_doc_ids,
                verification_status=overall_status,
            )
        except Exception as cache_err:
            logger.warning("Failed to store to semantic cache: %s", cache_err)

    return ChatMessageRead.model_validate(assistant_msg)
