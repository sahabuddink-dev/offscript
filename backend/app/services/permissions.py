"""Central permission service: compute the set of document IDs a user may access.

A user may access a document if:
  - They own it (Document.owner_id == user.id), OR
  - Another user has explicitly shared it with them (DocumentShare row).

The returned set is always derived server-side and never trusts client-supplied IDs.
"""
import uuid
from collections.abc import Sequence

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.user import DocumentShare, User


def accessible_doc_ids(db: Session, user_id: uuid.UUID) -> list[uuid.UUID]:
    """Return all non-deleted document IDs the given user may access."""
    user = db.get(User, user_id)
    if user is not None and user.is_superuser:
        rows = db.execute(
            select(Document.id).where(Document.status != "deleted")
        ).scalars().all()
        return list(rows)

    rows = db.execute(
        select(Document.id).where(
            Document.status != "deleted",
            or_(
                Document.owner_id == user_id,
                Document.id.in_(
                    select(DocumentShare.document_id).where(
                        DocumentShare.shared_with_user_id == user_id
                    )
                ),
            ),
        )
    ).scalars().all()
    return list(rows)


def filter_to_accessible(
    db: Session,
    user_id: uuid.UUID,
    requested_ids: Sequence[uuid.UUID | str],
) -> list[uuid.UUID]:
    """Intersect requested IDs with what the user is actually allowed to access.

    Never trusts arbitrary client-supplied document IDs. All filtering is
    computed server-side against the database.
    """
    if not requested_ids:
        return accessible_doc_ids(db, user_id)

    cleaned: list[uuid.UUID] = []
    for doc_id in requested_ids:
        try:
            cleaned.append(uuid.UUID(str(doc_id)))
        except ValueError:
            pass

    if not cleaned:
        return []

    allowed_set = set(accessible_doc_ids(db, user_id))
    return [doc_id for doc_id in cleaned if doc_id in allowed_set]
