import logging
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.services.vector_index.chroma import ChromaVectorIndex

logger = logging.getLogger(__name__)


def reconcile_orphaned_vectors(
    db: Session,
    vector_index: ChromaVectorIndex | Any | None = None,
) -> int:
    """Scan ChromaDB vectors and purge any whose parent document does not exist in PostgreSQL.

    Returns the number of orphaned documents purged.
    """
    index = vector_index or ChromaVectorIndex()
    collection = getattr(index, "_get_collection", lambda: None)()
    if collection is None:
        return 0

    try:
        # Get all stored vector metadatas
        data = collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
    except Exception as exc:
        logger.warning("Could not fetch ChromaDB metadata for reconciliation: %s", exc)
        return 0

    chroma_doc_ids: set[str] = set()
    for meta in metadatas:
        if meta and "doc_id" in meta:
            chroma_doc_ids.add(str(meta["doc_id"]))

    if not chroma_doc_ids:
        return 0

    # Query existing valid documents in PostgreSQL
    existing_db_ids = set(
        str(doc_id) for doc_id in db.scalars(
            select(Document.id).where(Document.status != "deleted")
        ).all()
    )

    orphaned_doc_ids = chroma_doc_ids - existing_db_ids
    purged_count = 0

    for orphan_id in orphaned_doc_ids:
        try:
            orphan_uuid = uuid.UUID(orphan_id)
            if hasattr(index, "delete_document"):
                index.delete_document(orphan_uuid)
            else:
                collection.delete(where={"doc_id": orphan_id})
            purged_count += 1
            logger.info("Reconciled orphaned vectors for non-existent document %s", orphan_id)
        except Exception as exc:
            logger.error("Failed to purge orphaned vectors for document %s: %s", orphan_id, exc)

    return purged_count
