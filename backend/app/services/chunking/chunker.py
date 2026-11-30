import re
import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import Chunk, Document, DocumentContent

TARGET_TOKENS = 350
OVERLAP_RATIO = 0.12
MAX_TABLE_ROWS_PER_CHUNK = 8
MAX_TABLE_WORDS_PER_CHUNK = 220


def _estimate_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text)))


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        text_values: list[str] = []
        for key in ("text", "value", "label", "name", "header"):
            if key in value:
                text_values.append(_safe_text(value[key]))
        if text_values:
            return " ".join(text_values)
        return " ".join(
            _safe_text(item) for item in value.values() if isinstance(item, (str, int, float, bool))
        )
    if isinstance(value, (list, tuple)):
        return " ".join(_safe_text(item) for item in value)
    return str(value)


def _extract_text_from_item(item: DocumentContent) -> str:
    content = item.content or {}
    if isinstance(content, dict):
        if "text" in content:
            return _safe_text(content["text"])
        if "headers" in content:
            headers = content.get("headers") or []
            rows = content.get("rows") or []
            table_rows = []
            if headers:
                table_rows.append(headers)
            table_rows.extend(rows)
            lines = [" | ".join(_safe_text(cell) for cell in row) for row in table_rows if row]
            return " ".join(lines)
        if "cells" in content:
            cells = content.get("cells") or []
            return " ".join(
                _safe_text(cell.get("value") if isinstance(cell, dict) else cell)
                for cell in cells
                if _safe_text(cell.get("value") if isinstance(cell, dict) else cell)
            )
        if "value" in content:
            return _safe_text(content["value"])
        if "description" in content:
            return _safe_text(content["description"])
        return " ".join(_safe_text(value) for value in content.values())
    return _safe_text(content)


def _flatten_table_rows(table_content: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    headers = table_content.get("headers") or []
    rows = table_content.get("rows") or []
    if not isinstance(headers, list):
        headers = []
    if not isinstance(rows, list):
        rows = []
    return [str(header) for header in headers], [
        [str(cell) for cell in row] if isinstance(row, list) else [str(row)]
        for row in rows
    ]


def _section_path_for_item(
    heading_stack: list[str],
    sheet_name: str | None,
    slide_number: int | None,
) -> str:
    path_parts: list[str] = []
    if sheet_name:
        path_parts.append(f"sheet:{sheet_name}")
    if slide_number is not None:
        path_parts.append(f"slide:{slide_number}")
    if heading_stack:
        path_parts.extend(heading_stack)
    if not path_parts:
        return "root"
    return "/".join(path_parts)


def _heading_text(item: DocumentContent) -> str:
    if item.content_type in {"heading", "title"}:
        text = _extract_text_from_item(item)
        return " ".join(text.split())
    return ""


def _build_embed_text(document_title: str, section_path: str, chunk_text: str) -> str:
    return " | ".join(part for part in [document_title, section_path, chunk_text] if part and part != "root")


def _chunk_word_ranges(
    text: str,
    target_tokens: int = TARGET_TOKENS,
    overlap_ratio: float = OVERLAP_RATIO,
) -> list[tuple[int, int]]:
    word_count = len(text.split())
    if not word_count:
        return []

    overlap_words = max(10, int(round(target_tokens * overlap_ratio)))
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < word_count:
        end = min(start + target_tokens, word_count)
        ranges.append((start, end))
        if end == word_count:
            break
        start = max(start + 1, end - overlap_words)
    return ranges


def _finalize_chunk(
    *,
    document_title: str,
    section_path: str,
    text: str,
    strategy: str,
    element_ids: Sequence[uuid.UUID],
    record_type: str,
    page_start: int | None,
    page_end: int | None,
) -> dict[str, Any]:
    normalized_text = " ".join(text.split())
    if not normalized_text:
        return {}
    token_count = _estimate_tokens(normalized_text)
    chunk = {
        "doc_id": None,
        "doc_version": 1,
        "owner_id": None,
        "page_start": page_start,
        "page_end": page_end,
        "section_path": section_path,
        "content_type": record_type,
        "text": normalized_text,
        "embed_text": _build_embed_text(document_title, section_path, normalized_text),
        "token_count": token_count,
        "element_ids": list(element_ids),
        "strategy": strategy,
        "tsv": None,
    }
    return chunk


def _emit_table_chunks(
    *,
    document_title: str,
    section_path: str,
    table_content: dict[str, Any],
    strategy: str,
    element_ids: Sequence[uuid.UUID],
    page_start: int | None,
    page_end: int | None,
) -> list[dict[str, Any]]:
    headers, rows = _flatten_table_rows(table_content)
    if not rows and not headers:
        return []

    header_line = " | ".join(headers) if headers else ""
    row_groups: list[list[str]] = []
    if rows:
        current_group: list[str] = []
        for row in rows:
            row_text = " | ".join(_safe_text(cell) for cell in row)
            current_group.append(row_text)
            if len(current_group) >= MAX_TABLE_ROWS_PER_CHUNK:
                row_groups.append(current_group)
                current_group = []
        if current_group:
            row_groups.append(current_group)
    if not row_groups:
        row_groups = [[header_line]] if header_line else [[]]

    chunks: list[dict[str, Any]] = []
    for group in row_groups:
        if header_line:
            lines = [header_line] + group
        else:
            lines = group
        chunk_text = " \n".join(lines)
        if _estimate_tokens(chunk_text) > MAX_TABLE_WORDS_PER_CHUNK and len(group) > 1:
            split_sets = [group[i : i + MAX_TABLE_ROWS_PER_CHUNK] for i in range(0, len(group), MAX_TABLE_ROWS_PER_CHUNK)]
            for split_group in split_sets:
                split_lines = [header_line] + split_group if header_line else split_group
                chunks.append(
                    _finalize_chunk(
                        document_title=document_title,
                        section_path=section_path,
                        text=" \n".join(split_lines),
                        strategy=strategy,
                        element_ids=list(element_ids),
                        record_type="table",
                        page_start=page_start,
                        page_end=page_end,
                    )
                )
            continue
        chunks.append(
            _finalize_chunk(
                document_title=document_title,
                section_path=section_path,
                text=chunk_text,
                strategy=strategy,
                element_ids=list(element_ids),
                record_type="table",
                page_start=page_start,
                page_end=page_end,
            )
        )
    return [chunk for chunk in chunks if chunk]


def _emit_prose_chunks(
    *,
    document_title: str,
    section_path: str,
    texts: list[str],
    strategy: str,
    element_ids: Sequence[uuid.UUID],
    page_numbers: Sequence[int | None],
    page_start: int | None,
    page_end: int | None,
    record_type: str = "paragraph",
) -> list[dict[str, Any]]:
    combined_text = " \n".join(text for text in texts if text).strip()
    if not combined_text:
        return []

    element_ranges: list[tuple[int, int]] = []
    word_offset = 0
    for text in texts:
        word_count = len(text.split())
        element_ranges.append((word_offset, word_offset + word_count))
        word_offset += word_count

    chunks: list[dict[str, Any]] = []
    combined_words = combined_text.split()
    for start, end in _chunk_word_ranges(combined_text):
        overlapping_elements = [
            index
            for index, (element_start, element_end) in enumerate(element_ranges)
            if element_start < end and element_end > start
        ]
        chunk_element_ids = [
            element_ids[index]
            for index in overlapping_elements
            if index < len(element_ids)
        ]
        chunk_pages = [
            page_numbers[index]
            for index in overlapping_elements
            if index < len(page_numbers) and page_numbers[index] is not None
        ]
        segment = " ".join(combined_words[start:end])
        chunks.append(
            _finalize_chunk(
                document_title=document_title,
                section_path=section_path,
                text=segment,
                strategy=strategy,
                element_ids=chunk_element_ids,
                record_type=record_type,
                page_start=min(chunk_pages) if chunk_pages else page_start,
                page_end=max(chunk_pages) if chunk_pages else page_end,
            )
        )
    return [chunk for chunk in chunks if chunk]


def chunk_document_content(
    items: Sequence[DocumentContent],
    *,
    document_title: str,
    strategy_name: str = "structure_aware",
    doc_version: int = 1,
    owner_id: uuid.UUID | None = None,
) -> list[dict[str, Any]]:
    if not items:
        return []
    if doc_version < 1:
        raise ValueError("Document version must be a positive integer.")
    if len({item.document_id for item in items}) != 1:
        raise ValueError("Chunking input must contain content from exactly one document.")

    heading_stack: list[str] = []
    current_sheet: str | None = None
    current_slide: int | None = None
    section_buckets: dict[str, list[str]] = {}
    section_ids: dict[str, list[uuid.UUID]] = {}
    section_page_numbers: dict[str, list[int | None]] = {}
    section_pages: dict[str, tuple[int | None, int | None]] = {}
    section_record_type: dict[str, str] = {}
    chunks: list[dict[str, Any]] = []

    for item in items:
        if item.content_type in {"heading", "title"}:
            heading = _heading_text(item)
            if heading:
                heading_stack = [heading]
                item_section = _section_path_for_item(
                    heading_stack,
                    current_sheet,
                    current_slide,
                )
                if item_section not in section_buckets:
                    section_buckets[item_section] = []
                    section_ids[item_section] = []
                    section_page_numbers[item_section] = []
                    section_pages[item_section] = (item.page_number, item.page_number)
                section_record_type[item_section] = item.content_type
            continue

        if item.sheet_name:
            current_sheet = item.sheet_name
        if item.slide_number is not None:
            current_slide = item.slide_number

        item_text = _extract_text_from_item(item)
        if not item_text and item.content_type not in {"table", "row", "worksheet", "chart_reference", "image_reference"}:
            continue

        if item.content_type in {"table", "row", "worksheet", "chart_reference", "image_reference"}:
            if item.content_type == "table" and isinstance(item.content, dict):
                section_path = _section_path_for_item(
                    heading_stack,
                    current_sheet,
                    current_slide,
                )
                table_chunks = _emit_table_chunks(
                    document_title=document_title,
                    section_path=section_path,
                    table_content=item.content,
                    strategy=strategy_name,
                    element_ids=[item.id],
                    page_start=item.page_number,
                    page_end=item.page_number,
                )
                if table_chunks:
                    for table_chunk in table_chunks:
                        if table_chunk:
                            table_chunk["doc_id"] = item.document_id
                            table_chunk["owner_id"] = None
                            chunks.append(table_chunk)
                    continue
            if item.content_type == "row" and isinstance(item.content, dict):
                section_path = _section_path_for_item(
                    heading_stack,
                    current_sheet,
                    current_slide,
                )
                row_text = _extract_text_from_item(item)
                if row_text:
                    emitted = _finalize_chunk(
                        document_title=document_title,
                        section_path=section_path,
                        text=row_text,
                        strategy=strategy_name,
                        element_ids=[item.id],
                        record_type="row",
                        page_start=item.page_number,
                        page_end=item.page_number,
                    )
                    if emitted:
                        emitted["doc_id"] = item.document_id
                        emitted["owner_id"] = None
                        chunks.append(emitted)
                        continue

        if item.content_type in {"paragraph", "ocr_text", "heading", "title", "text"}:
            section_path = _section_path_for_item(
                heading_stack,
                current_sheet,
                current_slide,
            )
            section_buckets.setdefault(section_path, [])
            section_ids.setdefault(section_path, [])
            section_page_numbers.setdefault(section_path, [])
            section_buckets[section_path].append(item_text)
            section_ids[section_path].append(item.id)
            section_page_numbers[section_path].append(item.page_number)
            section_pages.setdefault(section_path, (item.page_number, item.page_number))
            section_pages[section_path] = (
                min(section_pages[section_path][0], item.page_number) if item.page_number is not None else section_pages[section_path][0],
                max(section_pages[section_path][1], item.page_number) if item.page_number is not None else section_pages[section_path][1],
            )
            section_record_type[section_path] = item.content_type

    for section_path, texts in section_buckets.items():
        if not texts:
            continue
        element_ids = section_ids.get(section_path, [])
        page_start, page_end = section_pages.get(section_path, (None, None))
        chunk_list = _emit_prose_chunks(
            document_title=document_title,
            section_path=section_path,
            texts=texts,
            strategy=strategy_name,
            element_ids=element_ids,
            page_numbers=section_page_numbers.get(section_path, []),
            page_start=page_start,
            page_end=page_end,
            record_type=section_record_type.get(section_path, "paragraph"),
        )
        for chunk in chunk_list:
            if chunk:
                chunks.append(chunk)

    for chunk in chunks:
        if chunk:
            chunk["doc_id"] = items[0].document_id
            chunk["owner_id"] = owner_id
            chunk["doc_version"] = doc_version
    return chunks


def build_chunks_for_document(
    db: Session,
    document_id: uuid.UUID,
    *,
    strategy_name: str = "structure_aware",
    doc_version: int = 1,
    owner_id: uuid.UUID | None = None,
) -> list[Chunk]:
    document = db.get(Document, document_id)
    if document is None:
        raise ValueError("Document not found.")

    rows = db.scalars(
        select(DocumentContent)
        .where(DocumentContent.document_id == document_id)
        .order_by(DocumentContent.content_order)
    ).all()

    content_chunks = chunk_document_content(
        rows,
        document_title=document.filename,
        strategy_name=strategy_name,
        doc_version=doc_version,
        owner_id=owner_id,
    )
    chunk_records: list[Chunk] = []
    for chunk in content_chunks:
        chunk_record = Chunk(
            doc_id=document_id,
            doc_version=chunk["doc_version"],
            owner_id=chunk.get("owner_id"),
            page_start=chunk.get("page_start"),
            page_end=chunk.get("page_end"),
            section_path=chunk["section_path"],
            content_type=chunk["content_type"],
            text=chunk["text"],
            embed_text=chunk["embed_text"],
            token_count=chunk["token_count"],
            element_ids=chunk.get("element_ids") or [],
            strategy=chunk.get("strategy") or strategy_name,
            tsv=None,
        )
        chunk_records.append(chunk_record)
    return chunk_records


def persist_chunks_for_document(
    db: Session,
    document_id: uuid.UUID,
    *,
    doc_version: int = 1,
    owner_id: uuid.UUID | None = None,
    strategy_name: str = "structure_aware",
) -> list[Chunk]:
    """Replace one document version's chunks in the caller's transaction."""
    if doc_version < 1:
        raise ValueError("Document version must be a positive integer.")

    document = db.execute(
        select(Document)
        .where(Document.id == document_id)
        .with_for_update()
    ).scalar_one_or_none()
    if document is None:
        raise ValueError("Document not found.")

    chunk_records = build_chunks_for_document(
        db,
        document_id,
        strategy_name=strategy_name,
        doc_version=doc_version,
        owner_id=owner_id,
    )
    db.execute(
        delete(Chunk).where(
            Chunk.doc_id == document_id,
            Chunk.doc_version == doc_version,
        )
    )
    db.add_all(chunk_records)
    db.flush()
    return chunk_records
