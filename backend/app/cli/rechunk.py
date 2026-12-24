"""Management command to re-chunk (and optionally re-extract) existing documents without re-uploading.

Usage:
    PYTHONPATH=backend .venv/bin/python -m app.cli.rechunk
    PYTHONPATH=backend .venv/bin/python -m app.cli.rechunk --reextract
"""
from __future__ import annotations

import argparse
import logging
import uuid
from pathlib import Path

from collections import Counter

from sqlalchemy import delete, select

from app.database.connection import SessionLocal
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.processing import DocumentContent, DocumentProcessing
from app.services.chunking.chunker import STRATEGY_NAME, persist_chunks_for_document
from app.services.document_processing.base import build_extraction_report
from app.services.document_processing.pipeline import _extract as extract_document
from app.services.answer_cache import invalidate_document_cache
from app.services.storage import open_stored_document
from app.services.vector_index import PgVectorIndex

logger = logging.getLogger(__name__)


def rechunk_all_documents(
    *,
    reextract: bool = False,
    document_id: str | None = None,
    strategy_name: str = STRATEGY_NAME,
) -> int:
    """Re-chunk and re-index existing documents in PostgreSQL with pgvector."""
    vector_index = PgVectorIndex()
    processed_count = 0

    with SessionLocal() as db:
        stmt = select(Document).where(Document.status != "deleted")
        if document_id:
            stmt = stmt.where(Document.id == uuid.UUID(document_id))
        docs = db.scalars(stmt).all()

        for doc in docs:
            before_types = Counter(
                db.scalars(
                    select(Chunk.content_type).where(Chunk.doc_id == doc.id, Chunk.is_parent.is_(False))
                ).all()
            )
            if reextract:
                try:
                    with open_stored_document(doc.stored_filename, doc.file_path) as file_path:
                        extracted = extract_document(file_path, doc.file_type)
                except FileNotFoundError:
                    logger.warning("Skipping re-extract for %s: missing file %s", doc.id, doc.file_path)
                    continue
                db.execute(
                    delete(DocumentContent).where(DocumentContent.document_id == doc.id)
                )
                for order, item in enumerate(extracted, start=1):
                    db.add(
                        DocumentContent(
                            document_id=doc.id,
                            content_type=item.content_type,
                            content=item.content,
                            page_number=item.page_number,
                            slide_number=item.slide_number,
                            sheet_name=item.sheet_name,
                            cell_reference=item.cell_reference,
                            content_order=order,
                            source={
                                "filename": doc.filename,
                                "file_type": doc.file_type,
                                **item.source,
                            },
                        )
                    )
                job = db.get(DocumentProcessing, doc.id)
                if job is not None:
                    job.extraction_report = build_extraction_report(extracted, file_type=doc.file_type)
                db.flush()

            chunks = persist_chunks_for_document(
                db,
                doc.id,
                doc_version=1,
                owner_id=doc.owner_id,
                strategy_name=strategy_name,
            )
            indexed_count = vector_index.reindex_document_version(
                chunks,
                doc_id=doc.id,
                doc_version=1,
                db=db,
            )
            db.commit()
            try:
                invalidate_document_cache(doc.id)
            except Exception:
                pass
            child_chunks = [c for c in chunks if not getattr(c, "is_parent", False)]
            after_types = Counter(c.content_type for c in child_chunks)
            parent_count = sum(1 for c in chunks if getattr(c, "is_parent", False))
            print(
                f"Re-chunked {doc.filename} ({doc.id}) [{strategy_name}]: "
                f"before={dict(before_types)} -> after={dict(after_types)} "
                f"(parents={parent_count}, vectors={indexed_count})"
            )
            processed_count += 1

    return processed_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-chunk existing OffScript documents")
    parser.add_argument("--reextract", action="store_true", help="Also re-run Phase 1 extraction from stored files")
    parser.add_argument("--document-id", default=None, help="Optional single document UUID")
    args = parser.parse_args()
    count = rechunk_all_documents(reextract=args.reextract, document_id=args.document_id)
    print(f"Done. Re-chunked {count} document(s).")
