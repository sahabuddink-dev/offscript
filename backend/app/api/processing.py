import logging
import os
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.database.connection import get_db
from app.models import Chunk, Document, DocumentContent, DocumentProcessing
from app.models.user import User
from app.schemas.processing import (
    ExtractedContentListRead,
    ExtractedContentRead,
    ProcessingStartRead,
    ProcessingStatusRead,
)
from app.services.document_processing.pipeline import process_document
from app.services.permissions import accessible_doc_ids

logger = logging.getLogger(__name__)
router = APIRouter()


def _require_access(document_id: uuid.UUID, user: User, db: Session) -> Document:
    document = db.get(Document, document_id)
    if document is None or document.status == "deleted":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    allowed = set(accessible_doc_ids(db, user.id))
    if document_id not in allowed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return document


@router.post(
    "/{document_id}/process",
    response_model=ProcessingStartRead,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_document_processing(
    document_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ProcessingStartRead:
    document = db.scalar(
        select(Document)
        .where(Document.id == document_id)
        .with_for_update()
    )
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    allowed = set(accessible_doc_ids(db, current_user.id))
    if document_id not in allowed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    # Only the owner may trigger (re-)processing
    if document.owner_id != current_user.id and not current_user.is_superuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the document owner may trigger processing.",
        )

    job = db.get(DocumentProcessing, document_id)
    if job is not None and job.status in {"queued", "processing"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document processing is already in progress.",
        )

    now = datetime.now(timezone.utc)
    if job is None:
        job = DocumentProcessing(
            document_id=document_id,
            status="queued",
            started_at=None,
            completed_at=None,
        )
        db.add(job)
    else:
        job.status = "queued"
        job.error_message = None
        job.started_at = None
        job.completed_at = None
        job.updated_at = now

    try:
        db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Could not queue document processing for %s", document_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not start document processing.",
        ) from error

    # Pass owner_id into the pipeline so chunks are attributed correctly
    # Durable background processing via RQ with graceful fallback to BackgroundTasks
    try:
        if os.getenv("DISABLE_RQ_WORKER", "").lower() in ("true", "1"):
            raise RuntimeError("RQ worker disabled by environment configuration")
        from app.workers.document_worker import enqueue_processing
        enqueue_processing(document_id, owner_id=document.owner_id or current_user.id)
    except Exception as exc:
        logger.warning(
            "Redis/RQ enqueue failed (%s); falling back to FastAPI BackgroundTasks for document %s",
            exc,
            document_id,
        )
        background_tasks.add_task(
            process_document,
            document_id,
            None,
            owner_id=document.owner_id or current_user.id,
        )
    return ProcessingStartRead(
        document_id=document_id,
        status="queued",
        message="Document processing has been queued.",
    )


@router.get(
    "/{document_id}/processing",
    response_model=ProcessingStatusRead,
)
def get_processing_status(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ProcessingStatusRead:
    _require_access(document_id, current_user, db)
    job = db.get(DocumentProcessing, document_id)
    if job is None:
        return ProcessingStatusRead(document_id=document_id, status="not_started")
    reported_status = job.status
    if reported_status == "completed":
        missing_emb = db.scalar(
            select(Chunk.id)
            .where(
                Chunk.doc_id == document_id,
                Chunk.is_parent.is_(False),
                Chunk.embed_text != "",
                Chunk.embedding.is_(None),
            )
            .limit(1)
        )
        if missing_emb is not None:
            reported_status = "needs_reindex"
    return ProcessingStatusRead(
        document_id=document_id,
        status=reported_status,
        error_message=job.error_message,
        extraction_report=getattr(job, "extraction_report", None),
        started_at=job.started_at,
        completed_at=job.completed_at,
        updated_at=job.updated_at,
    )


@router.get(
    "/{document_id}/content",
    response_model=ExtractedContentListRead,
)
def get_extracted_content(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ExtractedContentListRead:
    _require_access(document_id, current_user, db)
    job = db.get(DocumentProcessing, document_id)
    items = db.scalars(
        select(DocumentContent)
        .where(DocumentContent.document_id == document_id)
        .order_by(DocumentContent.content_order)
    ).all()
    return ExtractedContentListRead(
        document_id=document_id,
        status=job.status if job else "not_started",
        error_message=job.error_message if job else None,
        extraction_report=getattr(job, "extraction_report", None) if job else None,
        items=[
            ExtractedContentRead.model_validate(item, from_attributes=True)
            for item in items
        ],
    )
