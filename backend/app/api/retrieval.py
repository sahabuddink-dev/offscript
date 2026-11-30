"""Retrieval API: POST /api/retrieval/query

Runs hybrid (dense + sparse + RRF + cross-encoder reranking) retrieval
restricted to documents the authenticated user is authorised to access.
Chunk text is always sourced from PostgreSQL — ChromaDB is never trusted
as the authoritative text store.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.database.connection import get_db
from app.models.user import User
from app.schemas.retrieval import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievalResultItem,
    StageLatencies,
)
from app.services.permissions import accessible_doc_ids, filter_to_accessible
from app.services.retrieval.hybrid import HybridRetriever, HybridRetrievalResponse

logger = logging.getLogger(__name__)
router = APIRouter()

# Singleton retriever — initialised lazily on first use so model loading
# does not block the FastAPI startup.
_retriever: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


@router.post("/query", response_model=RetrievalResponse)
def query_hybrid(
    body: RetrievalRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> RetrievalResponse:
    """Hybrid retrieval restricted to the caller's accessible documents.

    - If *document_ids* is provided, the intersection with accessible documents
      is used (fail-closed: empty intersection → empty results).
    - If *document_ids* is omitted, all accessible documents are searched.
    - Chunk text is always returned from PostgreSQL.
    """
    # Resolve accessible document IDs (server-side; never trust client-supplied IDs alone)
    if body.document_ids is not None:
        allowed = filter_to_accessible(db, current_user.id, body.document_ids)
    else:
        allowed = list(accessible_doc_ids(db, current_user.id))

    if not allowed:
        # Fail closed — no accessible documents
        return RetrievalResponse(
            query=body.query,
            total_candidates=0,
            results=[],
            latencies=StageLatencies(),
        )

    retriever = _get_retriever()
    try:
        response: HybridRetrievalResponse = retriever.retrieve(
            db,
            body.query,
            allowed_document_ids=allowed,
            top_k=body.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Hybrid retrieval failed for user %s", current_user.id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Retrieval failed due to an internal error.",
        ) from exc

    results = [
        RetrievalResultItem(
            chunk_id=r.chunk_id,
            doc_id=r.doc_id,
            score=r.score,
            text=r.text,
            document_filename=r.document_filename,
            page_start=r.page_start,
            page_end=r.page_end,
            section_path=r.section_path,
            content_type=r.content_type,
            rerank_score=r.rerank_score,
            rrf_score=r.rrf_score,
            rrf_rank=r.rrf_rank,
            dense_rank=r.dense_rank,
            sparse_rank=r.sparse_rank,
            metadata=r.metadata if isinstance(r.metadata, dict) else {},
        )
        for r in response.results
    ]

    lat = response.latencies
    return RetrievalResponse(
        query=response.query,
        total_candidates=response.total_candidates,
        results=results,
        latencies=StageLatencies(
            embed_ms=lat.embed_ms,
            dense_ms=lat.dense_ms,
            sparse_ms=lat.sparse_ms,
            fusion_ms=lat.fusion_ms,
            rerank_ms=lat.rerank_ms,
            db_fetch_ms=lat.db_fetch_ms,
            total_ms=lat.total_ms,
        ),
    )
