import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import func, literal_column, select
from sqlalchemy.orm import Session

from app.models import Chunk, Document

_ENGLISH_CONFIG = literal_column("'english'")
_SIMPLE_CONFIG = literal_column("'simple'")


@dataclass(frozen=True)
class SparseSearchResult:
    chunk_id: uuid.UUID
    score: float
    doc_id: uuid.UUID
    doc_version: int
    owner_id: uuid.UUID | None
    page_start: int | None
    page_end: int | None
    section_path: str
    content_type: str
    text: str
    element_ids: list[uuid.UUID] | None


def search_chunks_sparse(
    db: Session,
    query: str,
    *,
    allowed_document_ids: Sequence[uuid.UUID],
    limit: int = 10,
) -> list[SparseSearchResult]:
    """Search PostgreSQL chunk text via hybrid simple+english tsvector; authorization scope comes from caller."""
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    if limit < 1:
        raise ValueError("Search limit must be positive.")
    if not allowed_document_ids:
        return []

    document_ids = tuple(dict.fromkeys(allowed_document_ids))
    text_vector = func.to_tsvector(_ENGLISH_CONFIG, Chunk.text)
    fallback_vector = func.to_tsvector(_SIMPLE_CONFIG, Chunk.text).op("||")(text_vector)
    tsv_vector = func.coalesce(Chunk.tsv, fallback_vector)

    eng_query = func.websearch_to_tsquery(_ENGLISH_CONFIG, query)
    simple_query = func.websearch_to_tsquery(_SIMPLE_CONFIG, query)

    # Combine English rank (preserves existing GIN expression rank) with exact 'simple' rank on aliased tsv
    score = (
        func.ts_rank_cd(text_vector, eng_query)
        + func.ts_rank_cd(tsv_vector, simple_query)
    ).label("score")

    statement = (
        select(Chunk, score)
        .join(Document, Document.id == Chunk.doc_id)
        .where(
            Chunk.doc_id.in_(document_ids),
            Chunk.is_parent.is_(False),
            Document.status != "deleted",
            (tsv_vector.bool_op("@@")(eng_query)) | (tsv_vector.bool_op("@@")(simple_query)),
        )
        .order_by(score.desc(), Chunk.id)
        .limit(limit)
    )
    rows = db.execute(statement).all()
    return [
        SparseSearchResult(
            chunk_id=chunk.id,
            score=float(rank),
            doc_id=chunk.doc_id,
            doc_version=chunk.doc_version,
            owner_id=chunk.owner_id,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section_path=chunk.section_path,
            content_type=chunk.content_type,
            text=chunk.text,
            element_ids=chunk.element_ids,
        )
        for chunk, rank in rows
    ]
