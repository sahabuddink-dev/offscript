from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal
from app.models import Chunk, Document
from app.services.embeddings import BGEEmbedder, ChunkEmbedding

DEFAULT_UPSERT_BATCH_SIZE = 64


@dataclass(frozen=True)
class DenseSearchResult:
    chunk_id: uuid.UUID
    score: float
    doc_id: uuid.UUID
    doc_version: int
    content_type: str
    page_start: int | None = None
    page_end: int | None = None
    section_path: str | None = None
    owner_id: uuid.UUID | None = None
    distance: float | None = None
    text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page(self) -> int | None:
        return self.page_start

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.metadata:
            return self.metadata[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


class PgVectorIndex:
    """Persist and query BGE embeddings directly in PostgreSQL using pgvector."""

    def __init__(
        self,
        embedder: BGEEmbedder | Any | None = None,
        *,
        batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        self.embedder = embedder or BGEEmbedder()
        self.batch_size = batch_size

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        *,
        db: Session | None = None,
    ) -> int:
        """Embed chunks in batches and store vectors + model metadata in PostgreSQL."""
        if not chunks:
            return 0

        own_session = db is None
        session = db or SessionLocal()
        try:
            for start in range(0, len(chunks), self.batch_size):
                batch = chunks[start : start + self.batch_size]
                embedded: list[ChunkEmbedding] = self.embedder.embed_chunks(batch)
                if [r.chunk_id for r in embedded] != [c.id for c in batch]:
                    raise ValueError("Embedder results do not match the input chunk IDs and order.")
                for chunk, result in zip(batch, embedded):
                    chunk.embedding = result.embedding.vector
                    chunk.embedding_model = result.embedding.model_name
                    chunk.embedding_model_version = result.embedding.model_version
                    if own_session:
                        session.execute(
                            update(Chunk)
                            .where(Chunk.id == chunk.id)
                            .values(
                                embedding=result.embedding.vector,
                                embedding_model=result.embedding.model_name,
                                embedding_model_version=result.embedding.model_version,
                            )
                        )
            if own_session:
                session.commit()
            return len(chunks)
        except Exception:
            if own_session:
                session.rollback()
            raise
        finally:
            if own_session:
                session.close()

    def reindex_document_version(
        self,
        chunks: Sequence[Chunk],
        *,
        doc_id: uuid.UUID,
        doc_version: int,
        db: Session | None = None,
    ) -> int:
        """Embed current child chunks and clear embeddings on stale chunks of this version."""
        if doc_version < 1:
            raise ValueError("Document version must be a positive integer.")
        if any(chunk.doc_id != doc_id or chunk.doc_version != doc_version for chunk in chunks):
            raise ValueError("Reindex input must match the requested document and version.")

        indexable_chunks = [
            chunk
            for chunk in chunks
            if not getattr(chunk, "is_parent", False) and (chunk.embed_text or "").strip()
        ]
        current_ids = [chunk.id for chunk in indexable_chunks]

        own_session = db is None
        session = db or SessionLocal()
        try:
            if indexable_chunks:
                self.upsert_chunks(indexable_chunks, db=session)

            clear_stmt = update(Chunk).where(
                Chunk.doc_id == doc_id,
                Chunk.doc_version == doc_version,
                Chunk.embedding.is_not(None),
            )
            if current_ids:
                clear_stmt = clear_stmt.where(Chunk.id.notin_(current_ids))
            session.execute(
                clear_stmt.values(
                    embedding=None,
                    embedding_model=None,
                    embedding_model_version=None,
                )
            )
            if own_session:
                session.commit()
            return len(indexable_chunks)
        except Exception:
            if own_session:
                session.rollback()
            raise
        finally:
            if own_session:
                session.close()

    def delete_document_version(
        self,
        doc_id: uuid.UUID,
        doc_version: int,
        *,
        db: Session | None = None,
    ) -> None:
        """Clear embeddings for a specific document version."""
        if doc_version < 1:
            raise ValueError("Document version must be a positive integer.")
        own_session = db is None
        session = db or SessionLocal()
        try:
            session.execute(
                update(Chunk)
                .where(Chunk.doc_id == doc_id, Chunk.doc_version == doc_version)
                .values(
                    embedding=None,
                    embedding_model=None,
                    embedding_model_version=None,
                )
            )
            if own_session:
                session.commit()
        except Exception:
            if own_session:
                session.rollback()
            raise
        finally:
            if own_session:
                session.close()

    def delete_document(
        self,
        doc_id: uuid.UUID,
        *,
        db: Session | None = None,
    ) -> None:
        """Clear embeddings for all chunks of a document."""
        own_session = db is None
        session = db or SessionLocal()
        try:
            session.execute(
                update(Chunk)
                .where(Chunk.doc_id == doc_id)
                .values(
                    embedding=None,
                    embedding_model=None,
                    embedding_model_version=None,
                )
            )
            if own_session:
                session.commit()
        except Exception:
            if own_session:
                session.rollback()
            raise
        finally:
            if own_session:
                session.close()

    def query_similarity(
        self,
        query_vector: Sequence[float],
        top_k: int | Sequence[uuid.UUID | str] = 10,
        allowed_document_ids: Sequence[uuid.UUID | str] | None = None,
        *,
        db: Session | None = None,
    ) -> list[DenseSearchResult]:
        """Run pgvector cosine similarity search scoped to allowed_document_ids."""
        if not isinstance(top_k, int) and isinstance(top_k, Sequence):
            allowed_document_ids = top_k
            top_k = 10

        if query_vector is None or len(query_vector) == 0:
            raise ValueError("Query vector cannot be empty.")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("Search limit top_k must be positive.")
        if not allowed_document_ids:
            return []

        clean_doc_ids: list[uuid.UUID] = []
        for doc_id in allowed_document_ids:
            if doc_id is not None and str(doc_id).strip():
                clean_doc_ids.append(
                    doc_id if isinstance(doc_id, uuid.UUID) else uuid.UUID(str(doc_id))
                )
        clean_doc_ids = list(dict.fromkeys(clean_doc_ids))
        if not clean_doc_ids:
            return []

        vector_values = [float(v) for v in query_vector]
        distance = Chunk.embedding.cosine_distance(vector_values).label("distance")

        stmt = (
            select(Chunk, distance)
            .join(Document, Document.id == Chunk.doc_id)
            .where(
                Chunk.doc_id.in_(clean_doc_ids),
                Chunk.is_parent.is_(False),
                Chunk.embedding.is_not(None),
                Document.status != "deleted",
                Chunk.embedding_model == self.embedder.model_name,
                Chunk.embedding_model_version == self.embedder.model_version,
            )
            .order_by(distance.asc(), Chunk.id.asc())
            .limit(top_k)
        )

        own_session = db is None
        session = db or SessionLocal()
        try:
            rows = session.execute(stmt).all()
            results: list[DenseSearchResult] = []
            for chunk, raw_distance in rows:
                dist = float(raw_distance) if raw_distance is not None else 1.0
                score = max(-1.0, min(1.0, 1.0 - dist))
                results.append(
                    DenseSearchResult(
                        chunk_id=chunk.id,
                        score=score,
                        doc_id=chunk.doc_id,
                        doc_version=chunk.doc_version,
                        content_type=chunk.content_type,
                        page_start=chunk.page_start,
                        page_end=chunk.page_end,
                        section_path=chunk.section_path,
                        owner_id=chunk.owner_id,
                        distance=dist,
                        text=None,
                        metadata={
                            "doc_id": str(chunk.doc_id),
                            "doc_version": chunk.doc_version,
                            "content_type": chunk.content_type,
                            **(
                                {"owner_id": str(chunk.owner_id)}
                                if chunk.owner_id is not None
                                else {}
                            ),
                            **(
                                {"page_start": chunk.page_start}
                                if chunk.page_start is not None
                                else {}
                            ),
                        },
                    )
                )
            return results
        finally:
            if own_session:
                session.close()
