import codecs
import logging
import mimetypes
import os
import uuid
import zipfile
import zlib
from pathlib import Path
from typing import Final

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import exists, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.database.connection import get_db
from app.models import Chunk, Document, DocumentProcessing
from app.models.user import DocumentShare, User
from app.schemas.auth import ShareDocumentRequest, ShareDocumentResponse
from app.schemas.document import (
    DocumentListResponse,
    DocumentRead,
    MessageResponse,
)
from app.services.permissions import accessible_doc_ids
from app.services.storage import (
    delete_from_supabase,
    download_from_supabase,
    parse_supabase_uri,
    supabase_storage_enabled,
    upload_to_supabase,
)

logger = logging.getLogger(__name__)
router = APIRouter()

STORAGE_DIR = Path(__file__).resolve().parents[3] / "storage" / "documents"
ALLOWED_EXTENSIONS: Final = {".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv"}
CHUNK_SIZE: Final = 1024 * 1024
ZIP_METADATA_LIMIT: Final = 1024 * 1024

OFFICE_PACKAGE_CONTENT: Final = {
    ".docx": (
        "word/document.xml",
        b"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
    ),
    ".xlsx": (
        "xl/workbook.xml",
        b"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
    ),
    ".pptx": (
        "ppt/presentation.xml",
        b"application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml",
    ),
}

MIME_TYPES: Final = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
}


def _safe_original_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    safe_filename = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if (
        not safe_filename
        or safe_filename in {".", ".."}
        or len(safe_filename) > 255
        or any(ord(character) < 32 or ord(character) == 127 for character in safe_filename)
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is invalid.",
        )

    return safe_filename


async def _write_upload(upload: UploadFile, destination: Path, extension: str) -> tuple[int, bytes]:
    file_size = 0
    header = bytearray()
    text_decoder = codecs.getincrementaldecoder("utf-8-sig")() if extension == ".txt" else None

    with destination.open("xb") as output:
        while chunk := await upload.read(CHUNK_SIZE):
            output.write(chunk)
            file_size += len(chunk)

            if len(header) < 1024:
                header.extend(chunk[: 1024 - len(header)])

            if text_decoder is not None:
                try:
                    text_decoder.decode(chunk)
                except UnicodeDecodeError as error:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Text documents must contain valid UTF-8 text.",
                    ) from error

        if text_decoder is not None:
            try:
                text_decoder.decode(b"", final=True)
            except UnicodeDecodeError as error:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Text documents must contain valid UTF-8 text.",
                ) from error

    return file_size, bytes(header)


def _validate_office_document(file_path: Path, extension: str) -> None:
    required_member, content_type = OFFICE_PACKAGE_CONTENT[extension]

    try:
        with zipfile.ZipFile(file_path) as package:
            names = set(package.namelist())
            if (
                "[Content_Types].xml" not in names
                or "_rels/.rels" not in names
                or required_member not in names
                or package.getinfo(required_member).file_size == 0
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="File contents do not match the selected Office document type.",
                )

            content_types = package.getinfo("[Content_Types].xml")
            if content_types.file_size > ZIP_METADATA_LIMIT:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Office document package metadata is invalid.",
                )
            if content_type not in package.read(content_types):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="File contents do not match the selected Office document type.",
                )
    except (
        OSError,
        RuntimeError,
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        zlib.error,
    ) as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Office document package is invalid.",
        ) from error


def _validate_document_content(file_path: Path, extension: str, header: bytes) -> None:
    if extension == ".pdf" and b"%PDF-" not in header:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File contents do not match the PDF extension.",
        )
    if extension in OFFICE_PACKAGE_CONTENT:
        _validate_office_document(file_path, extension)


def _storage_path(stored_filename: str) -> Path:
    candidate = Path(stored_filename)
    try:
        uuid.UUID(candidate.stem)
    except ValueError as error:
        raise ValueError("Stored document filename is invalid.") from error
    if (
        candidate.name != stored_filename
        or candidate.suffix.lower() not in ALLOWED_EXTENSIONS
        or "\\" in stored_filename
    ):
        raise ValueError("Stored document filename is invalid.")
    return STORAGE_DIR / stored_filename


def _remove_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove temporary document file %s", path.name)


def _get_vector_index():
    from app.services.vector_index import PgVectorIndex
    return PgVectorIndex()


def _require_document_access(
    document_id: uuid.UUID,
    user: User,
    db: Session,
) -> Document:
    """Return the document if the user may access it, else raise 404."""
    document = db.get(Document, document_id)
    if document is None or document.status == "deleted":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    allowed = set(accessible_doc_ids(db, user.id))
    if document_id not in allowed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return document


@router.post(
    "/upload",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentRead:
    temporary_path: Path | None = None
    stored_path: Path | None = None
    supabase_uri: str | None = None
    saved = False

    try:
        original_filename = _safe_original_filename(file.filename)
        extension = Path(original_filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported file type. Supported formats: PDF, DOCX, XLSX, PPTX, and TXT.",
            )

        try:
            STORAGE_DIR.mkdir(parents=True, exist_ok=True)
            temporary_path = STORAGE_DIR / f".{uuid.uuid4()}.upload"
            stored_filename = f"{uuid.uuid4()}{extension}"

            file_size, header = await _write_upload(file, temporary_path, extension)
            if file_size == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Empty files cannot be uploaded.",
                )
            _validate_document_content(temporary_path, extension, header)

            if supabase_storage_enabled():
                object_key = f"{current_user.id}/{stored_filename}"
                content_type = MIME_TYPES.get(extension, "application/octet-stream")
                supabase_uri = upload_to_supabase(
                    temporary_path,
                    object_key,
                    content_type=content_type,
                )
                _remove_file(temporary_path)
                temporary_path = None
                recorded_file_path = supabase_uri
            else:
                stored_path = STORAGE_DIR / stored_filename
                os.replace(temporary_path, stored_path)
                recorded_file_path = str(stored_path.resolve())

            document = Document(
                owner_id=current_user.id,
                filename=original_filename,
                stored_filename=stored_filename,
                file_type=extension.removeprefix("."),
                file_size=file_size,
                file_path=recorded_file_path,
                status="uploaded",
            )
            db.add(document)
            db.flush()
            db.refresh(document)
            response = DocumentRead.model_validate(document)
            db.commit()
            saved = True
            return response
        except HTTPException:
            db.rollback()
            raise
        except Exception as error:
            db.rollback()
            logger.exception("Document upload failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document upload failed.",
            ) from error
    finally:
        if not saved:
            if temporary_path is not None:
                _remove_file(temporary_path)
            if stored_path is not None:
                _remove_file(stored_path)
            if supabase_uri is not None:
                try:
                    delete_from_supabase(supabase_uri)
                except Exception:
                    logger.warning("Could not clean up Supabase object %s", supabase_uri)
        await file.close()


def _to_document_read(
    document: Document,
    processing_status: str | None,
    *,
    has_missing_embeddings: bool = False,
) -> DocumentRead:
    payload = DocumentRead.model_validate(document)
    if document.status != "deleted" and processing_status:
        payload.status = (
            "needs_reindex"
            if processing_status == "completed" and has_missing_embeddings
            else processing_status
        )
    return payload


@router.get("/", response_model=DocumentListResponse)
def list_documents(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentListResponse:
    allowed = accessible_doc_ids(db, current_user.id)
    if not allowed:
        return DocumentListResponse(documents=[])
    missing_emb_subq = exists(
        select(Chunk.id).where(
            Chunk.doc_id == Document.id,
            Chunk.is_parent.is_(False),
            Chunk.embed_text != "",
            Chunk.embedding.is_(None),
        )
    )
    rows = db.execute(
        select(Document, DocumentProcessing.status, missing_emb_subq)
        .outerjoin(DocumentProcessing, DocumentProcessing.document_id == Document.id)
        .where(Document.id.in_(allowed))
        .order_by(Document.created_at.desc(), Document.id)
    ).all()
    return DocumentListResponse(
        documents=[
            _to_document_read(document, proc_status, has_missing_embeddings=bool(missing_emb))
            for document, proc_status, missing_emb in rows
        ]
    )


@router.get("/{document_id}/download")
def download_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Stream the original file bytes for an accessible document."""
    document = _require_document_access(document_id, current_user, db)

    extension = Path(document.stored_filename).suffix.lower()
    media_type = MIME_TYPES.get(extension, "application/octet-stream")
    safe_name = document.filename.replace('"', "").replace("\\", "")

    if parse_supabase_uri(document.file_path) is not None:
        try:
            payload = download_from_supabase(document.file_path)
        except FileNotFoundError as error:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document file is not available.",
            ) from error
        except Exception as error:
            logger.exception("Supabase download failed for document %s", document_id)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Could not download document from storage.",
            ) from error
        return StreamingResponse(
            iter([payload]),
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{safe_name}"',
            },
        )

    try:
        stored_path = _storage_path(document.stored_filename)
    except ValueError as error:
        logger.exception("Invalid stored filename for document %s", document_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document metadata is invalid.",
        ) from error

    if not stored_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file is not available.",
        )

    def _streamer():
        with stored_path.open("rb") as fh:
            while True:
                chunk = fh.read(CHUNK_SIZE)
                if not chunk:
                    break
                yield chunk

    return StreamingResponse(
        _streamer(),
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}"',
            "Content-Length": str(stored_path.stat().st_size),
        },
    )


@router.get("/{document_id}", response_model=DocumentRead)
def get_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentRead:
    document = _require_document_access(document_id, current_user, db)
    processing = db.get(DocumentProcessing, document_id)
    missing_emb = False
    if processing and processing.status == "completed":
        missing_emb = bool(
            db.scalar(
                select(Chunk.id)
                .where(
                    Chunk.doc_id == document_id,
                    Chunk.is_parent.is_(False),
                    Chunk.embed_text != "",
                    Chunk.embedding.is_(None),
                )
                .limit(1)
            )
        )
    return _to_document_read(
        document,
        processing.status if processing else None,
        has_missing_embeddings=missing_emb,
    )


@router.delete("/{document_id}", response_model=MessageResponse)
def delete_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> MessageResponse:
    document = _require_document_access(document_id, current_user, db)

    # Only owner may delete
    if document.owner_id != current_user.id and not current_user.is_superuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the document owner may delete it.",
        )

    is_supabase_file = parse_supabase_uri(document.file_path) is not None
    stored_path: Path | None = None
    if not is_supabase_file:
        try:
            stored_path = _storage_path(document.stored_filename)
        except ValueError as error:
            logger.exception("Stored filename for document %s is invalid", document_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document metadata is invalid.",
            ) from error

    # Clean up vectors when using an external/mocked vector index; with PgVectorIndex,
    # ON DELETE CASCADE removes chunk embeddings atomically with the Document row.
    from app.services.vector_index import PgVectorIndex

    vector_index = _get_vector_index()
    if not isinstance(vector_index, PgVectorIndex):
        try:
            vector_index.delete_document(document_id)
        except Exception as vector_error:
            logger.exception("Vector index cleanup failed for document %s: %s", document_id, vector_error)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vector index is unavailable; document could not be completely deleted.",
            ) from vector_error

    if is_supabase_file:
        try:
            delete_from_supabase(document.file_path)
            db.delete(document)
            db.commit()
        except Exception as error:
            db.rollback()
            logger.exception("Document deletion failed for document %s", document_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document deletion failed.",
            ) from error
    else:
        assert stored_path is not None
        staged_path = STORAGE_DIR / f".{document_id}.deleting"
        staged = False
        try:
            if stored_path.exists():
                os.replace(stored_path, staged_path)
                staged = True
            else:
                logger.warning("Stored file is missing for document %s", document_id)

            db.delete(document)
            db.commit()
        except (OSError, SQLAlchemyError) as error:
            db.rollback()
            if staged:
                try:
                    os.replace(staged_path, stored_path)
                except OSError:
                    logger.exception("Could not restore file for document %s", document_id)
            logger.exception("Document deletion failed for document %s", document_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document deletion failed.",
            ) from error

        if staged:
            try:
                staged_path.unlink()
            except OSError as error:
                logger.exception("Could not remove deleted file for document %s", document_id)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Document metadata was deleted, but file cleanup failed.",
                ) from error

    try:
        from app.services.answer_cache import invalidate_document_cache
        invalidate_document_cache(document_id)
    except Exception as cache_err:
        logger.warning("Cache invalidation failed on document %s deletion: %s", document_id, cache_err)

    return MessageResponse(message="Document deleted successfully.")


@router.post("/{document_id}/share", response_model=ShareDocumentResponse, status_code=201)
def share_document(
    document_id: uuid.UUID,
    body: ShareDocumentRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ShareDocumentResponse:
    """Owner grants another user read access to a document."""
    document = db.get(Document, document_id)
    if document is None or document.status == "deleted":
        raise HTTPException(status_code=404, detail="Document not found.")
    if document.owner_id != current_user.id and not current_user.is_superuser:
        raise HTTPException(status_code=403, detail="Only the document owner may share it.")

    target = db.scalar(select(User).where(User.email == body.shared_with_email.lower().strip()))
    if target is None:
        raise HTTPException(status_code=404, detail="Target user not found.")
    if target.id == current_user.id:
        raise HTTPException(status_code=400, detail="Cannot share a document with yourself.")

    existing = db.scalar(
        select(DocumentShare).where(
            DocumentShare.document_id == document_id,
            DocumentShare.shared_with_user_id == target.id,
        )
    )
    if existing is not None:
        return ShareDocumentResponse.model_validate(existing)

    share = DocumentShare(
        document_id=document_id,
        shared_with_user_id=target.id,
        granted_by_user_id=current_user.id,
    )
    db.add(share)
    try:
        db.commit()
        db.refresh(share)
    except SQLAlchemyError as error:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not create share.") from error

    return ShareDocumentResponse.model_validate(share)
