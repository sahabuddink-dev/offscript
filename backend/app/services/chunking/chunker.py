"""Hierarchical, sentence-aware, token-counted chunker (hierarchical_v3)."""
from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app.core.config import CHUNKING_STRATEGY
from app.models import Chunk, Document, DocumentContent
from app.services.chunking.aliases import build_aliased_text, expand_search_aliases
from app.services.document_processing.cleaner import clean_extracted_text

STRATEGY_NAME = CHUNKING_STRATEGY

# Real BGE token budgets
TARGET_REAL_TOKENS = 280
MAX_REAL_TOKENS = 400
MIN_REAL_TOKENS = 60
PARENT_MAX_REAL_TOKENS = 800
MIN_QUALITY_TOKENS = 20
MAX_NOISE_RATIO = 0.45

MAX_TABLE_ROWS_PER_CHUNK = 8
MAX_ATOMIC_XLSX_ROWS = 60
XLSX_ROW_GROUP_SIZE = 25

_TOKENIZER: Any = None
_TOKENIZER_LOADED = False


def _get_bge_tokenizer() -> Any:
    """Lazy-load BGE tokenizer singleton with offline fallback."""
    global _TOKENIZER, _TOKENIZER_LOADED
    if _TOKENIZER_LOADED:
        return _TOKENIZER
    _TOKENIZER_LOADED = True
    try:
        from transformers import AutoTokenizer

        try:
            _TOKENIZER = AutoTokenizer.from_pretrained(
                "BAAI/bge-base-en-v1.5", local_files_only=True
            )
        except Exception:
            _TOKENIZER = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
    except Exception:
        _TOKENIZER = None
    return _TOKENIZER


def count_real_tokens(text: str) -> int:
    """Count tokens using the BGE tokenizer (falls back to 1.35x word count if unavailable)."""
    if not text or not text.strip():
        return 0
    tok = _get_bge_tokenizer()
    if tok is not None:
        try:
            return len(tok.encode(text, add_special_tokens=False))
        except Exception:
            pass
    words = len(re.findall(r"\S+", text))
    return max(1, int(round(words * 1.35)))


def compute_noise_ratio(text: str) -> float:
    """Compute ratio of symbol/noise glyphs to non-whitespace characters."""
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return 0.0
    allowed_punct = set(".,;:?!'\"()-_/+*=<>{}[]|\\@#%&~`")
    noise_count = sum(
        1
        for ch in chars
        if not ch.isalnum() and ch not in allowed_punct
    )
    return round(noise_count / len(chars), 4)


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return clean_extracted_text(value)
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        if "text" in value:
            return clean_extracted_text(str(value["text"]))
        text_values: list[str] = []
        for key in ("value", "label", "name", "header", "description"):
            if key in value and value[key] is not None:
                text_values.append(_safe_text(value[key]))
        if text_values:
            return " ".join(part for part in text_values if part)
        return " ".join(_safe_text(v) for v in value.values() if v is not None).strip()
    if isinstance(value, (list, tuple)):
        return " ".join(_safe_text(item) for item in value if item is not None).strip()
    return clean_extracted_text(str(value))


def _extract_text_from_item(item: DocumentContent) -> str:
    content = item.content if isinstance(item.content, dict) else {"text": item.content}
    ctype = (item.content_type or "").lower()
    if ctype in ("code", "figure"):
        raw = content.get("text") or content.get("description") or content.get("reference") or ""
        return clean_extracted_text(str(raw), preserve_line_breaks=True)
    if "text" in content and content["text"]:
        return clean_extracted_text(str(content["text"]))
    if "description" in content and content["description"]:
        return clean_extracted_text(str(content["description"]))
    if "cells" in content and isinstance(content["cells"], list):
        return " | ".join(_safe_text(cell) for cell in content["cells"] if _safe_text(cell))
    if "reference" in content:
        return clean_extracted_text(str(content["reference"]))
    return _safe_text(content)


def _flatten_table_rows(table_content: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    raw_headers = table_content.get("header_hierarchy") or table_content.get("headers") or []
    headers = [_safe_text(h) for h in raw_headers]
    raw_rows = table_content.get("rows") or []
    rows: list[list[str]] = []
    for row in raw_rows:
        if isinstance(row, list):
            cleaned = [_safe_text(cell) for cell in row]
            if any(cleaned):
                rows.append(cleaned)
    return headers, rows


def _format_table_text(
    headers: list[str],
    rows: list[list[str]],
    *,
    caption: str = "",
) -> str:
    """Format table into a plain-text linearised representation good for both FTS and LLMs."""
    lines: list[str] = []
    if caption:
        lines.append(caption.strip())
    clean_headers = [h for h in headers if h]
    if clean_headers:
        lines.append(" | ".join(clean_headers))
    for row in rows:
        if clean_headers and len(row) == len(headers):
            pairs = [
                f"{headers[idx] or f'Col{idx+1}'}: {row[idx]}"
                for idx in range(len(row))
                if row[idx]
            ]
            if pairs:
                lines.append(" ; ".join(pairs))
        else:
            vals = [c for c in row if c]
            if vals:
                lines.append(" | ".join(vals))
    return "\n".join(lines).strip()


def split_sentences(text: str) -> list[str]:
    """Split prose into whole sentences without breaking common abbreviations or decimals."""
    if not text or not text.strip():
        return []
    protected = text
    abbrevs = ["e.g.", "i.e.", "etc.", "vs.", "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Fig.", "No."]
    placeholders: dict[str, str] = {}
    for idx, abbr in enumerate(abbrevs):
        token = f"__ABBR_{idx}__"
        if abbr in protected:
            placeholders[token] = abbr
            protected = protected.replace(abbr, token)

    protected = re.sub(r"^(\d+)\.\s+", r"\1__DOT__ ", protected)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", protected)

    sentences: list[str] = []
    for part in parts:
        restored = part.replace("__DOT__ ", ". ")
        for token, abbr in placeholders.items():
            restored = restored.replace(token, abbr)
        restored = restored.strip()
        if restored:
            sentences.append(restored)
    return sentences if sentences else [text.strip()]


def _split_oversized_sentence(sentence: str, max_tokens: int) -> list[str]:
    """Emergency split on clause/word boundaries only if a single sentence > max_tokens."""
    if count_real_tokens(sentence) <= max_tokens:
        return [sentence]
    words = sentence.split()
    pieces: list[str] = []
    cur: list[str] = []
    for w in words:
        candidate = " ".join(cur + [w])
        if cur and count_real_tokens(candidate) > max_tokens:
            pieces.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _format_location_tag(items: Sequence[DocumentContent]) -> str:
    pages = sorted({it.page_number for it in items if getattr(it, "page_number", None) is not None})
    if pages:
        return f"Page {pages[0]}" if len(pages) == 1 else f"Pages {pages[0]}-{pages[-1]}"
    slides = sorted({it.slide_number for it in items if getattr(it, "slide_number", None) is not None})
    if slides:
        return f"Slide {slides[0]}" if len(slides) == 1 else f"Slides {slides[0]}-{slides[-1]}"
    sheets = list(dict.fromkeys(it.sheet_name for it in items if getattr(it, "sheet_name", None)))
    cells = [it.cell_reference for it in items if getattr(it, "cell_reference", None)]
    if sheets:
        return f"Sheet {sheets[0]}" + (f" {cells[0]}" if len(cells) == 1 else "")
    return ""


def _build_embed_text(
    document_title: str,
    section_path: str,
    chunk_text: str,
    *,
    location_tag: str = "",
    strategy_name: str = STRATEGY_NAME,
    extra_aliases: list[str] | None = None,
) -> str:
    clean_title = (document_title or "Document").strip()
    clean_path = (section_path or "root").strip()
    if strategy_name == "hierarchical_v3":
        loc_part = f" [{location_tag}]" if location_tag else ""
        header = f"Doc: {clean_title} > {clean_path}{loc_part}"
        body = build_aliased_text(chunk_text.strip(), extra_aliases=extra_aliases)
        return f"{header}\n{body}"
    return f"Document: {clean_title} > {clean_path}\n{chunk_text.strip()}"


def _make_chunk_dict(
    *,
    text: str,
    embed_text: str,
    section_path: str,
    heading_level: int | None,
    content_type: str,
    items: Sequence[DocumentContent],
    strategy_name: str,
    is_parent: bool = False,
    parent_chunk_id: uuid.UUID | None = None,
    chunk_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    pages = [item.page_number for item in items if item.page_number is not None]
    slides = [item.slide_number for item in items if item.slide_number is not None]
    locations = pages or slides
    real_tokens = count_real_tokens(text)
    return {
        "id": chunk_id or uuid.uuid4(),
        "page_start": min(locations) if locations else None,
        "page_end": max(locations) if locations else None,
        "section_path": section_path,
        "heading_level": heading_level,
        "content_type": content_type,
        "text": text,
        "embed_text": embed_text,
        "token_count": real_tokens,
        "token_count_real": real_tokens,
        "has_noise_ratio": compute_noise_ratio(text),
        "element_ids": [item.id for item in items if getattr(item, "id", None) is not None],
        "strategy": strategy_name,
        "is_parent": is_parent,
        "parent_chunk_id": parent_chunk_id,
    }


def _emit_table_chunks(
    item: DocumentContent,
    *,
    document_title: str,
    section_path: str,
    heading_level: int | None,
    strategy_name: str,
) -> list[dict[str, Any]]:
    content = item.content if isinstance(item.content, dict) else {}
    caption = clean_extracted_text(str(content.get("caption") or "")) if strategy_name == "hierarchical_v3" else ""
    headers, rows = _flatten_table_rows(content)
    loc_tag = _format_location_tag([item])

    if not headers and not rows:
        raw_text = _extract_text_from_item(item)
        if not raw_text:
            return []
        return [
            _make_chunk_dict(
                text=raw_text,
                embed_text=_build_embed_text(document_title, section_path, raw_text, location_tag=loc_tag, strategy_name=strategy_name),
                section_path=section_path,
                heading_level=heading_level,
                content_type="table",
                items=[item],
                strategy_name=strategy_name,
            )
        ]

    full_text = _format_table_text(headers, rows, caption=caption)
    if len(rows) <= MAX_TABLE_ROWS_PER_CHUNK and count_real_tokens(full_text) <= MAX_REAL_TOKENS:
        return [
            _make_chunk_dict(
                text=full_text,
                embed_text=_build_embed_text(document_title, section_path, full_text, location_tag=loc_tag, strategy_name=strategy_name),
                section_path=section_path,
                heading_level=heading_level,
                content_type="table",
                items=[item],
                strategy_name=strategy_name,
            )
        ]

    chunks: list[dict[str, Any]] = []
    batch: list[list[str]] = []
    for row in rows:
        candidate = _format_table_text(headers, batch + [row], caption=caption)
        if batch and (
            len(batch) >= MAX_TABLE_ROWS_PER_CHUNK
            or count_real_tokens(candidate) > MAX_REAL_TOKENS
        ):
            table_text = _format_table_text(headers, batch, caption=caption)
            chunks.append(
                _make_chunk_dict(
                    text=table_text,
                    embed_text=_build_embed_text(document_title, section_path, table_text, location_tag=loc_tag, strategy_name=strategy_name),
                    section_path=section_path,
                    heading_level=heading_level,
                    content_type="table",
                    items=[item],
                    strategy_name=strategy_name,
                )
            )
            batch = [row]
        else:
            batch.append(row)

    if batch:
        table_text = _format_table_text(headers, batch, caption=caption)
        chunks.append(
            _make_chunk_dict(
                text=table_text,
                embed_text=_build_embed_text(document_title, section_path, table_text, location_tag=loc_tag, strategy_name=strategy_name),
                section_path=section_path,
                heading_level=heading_level,
                content_type="table",
                items=[item],
                strategy_name=strategy_name,
            )
        )
    return chunks


def _emit_prose_and_list_chunks(
    unit_items: Sequence[tuple[DocumentContent, str]],
    *,
    document_title: str,
    section_path: str,
    heading_level: int | None,
    strategy_name: str,
) -> list[dict[str, Any]]:
    """Pack sentences, inline equations, and list items within a single section."""
    if not unit_items:
        return []

    # Collect atomic records: (text, item, is_list_item, extra_aliases, keep_short)
    atoms: list[tuple[str, DocumentContent, bool, list[str], bool]] = []
    for item, raw_text in unit_items:
        ctype = (item.content_type or "").lower()
        content_dict = item.content if isinstance(item.content, dict) else {}
        extra_aliases: list[str] = []
        if content_dict.get("plain_text_alias"):
            alias_str = str(content_dict["plain_text_alias"])
            extra_aliases.append(alias_str)
            extra_aliases.extend(expand_search_aliases(alias_str))

        if ctype == "list_item":
            for piece in _split_oversized_sentence(raw_text, MAX_REAL_TOKENS):
                atoms.append((piece, item, True, extra_aliases, True))
        elif ctype == "equation":
            atoms.append((raw_text, item, False, extra_aliases, True))
        else:
            for sent in split_sentences(raw_text):
                for piece in _split_oversized_sentence(sent, MAX_REAL_TOKENS):
                    atoms.append((piece, item, False, extra_aliases, ctype == "caption"))

    if not atoms:
        return []

    lead_in: str | None = None
    if len(atoms) >= 2 and not atoms[0][2] and atoms[1][2] and atoms[0][0].rstrip().endswith(":"):
        lead_in = atoms[0][0]

    chunks: list[dict[str, Any]] = []
    idx = 0
    while idx < len(atoms):
        selected: list[tuple[str, DocumentContent, bool, list[str], bool]] = []
        prefix_text = ""
        if lead_in and idx > 0 and atoms[idx][2] and lead_in not in atoms[idx][0]:
            prefix_text = lead_in + " "

        while idx < len(atoms):
            cand_texts = [a[0] for a in selected] + [atoms[idx][0]]
            cand_str = prefix_text + " ".join(cand_texts)
            tok_len = count_real_tokens(cand_str)
            if selected and tok_len > TARGET_REAL_TOKENS and tok_len > MAX_REAL_TOKENS:
                break
            if selected and tok_len > TARGET_REAL_TOKENS and count_real_tokens(prefix_text + " ".join(a[0] for a in selected)) >= MIN_REAL_TOKENS:
                break
            selected.append(atoms[idx])
            idx += 1

        chunk_text = (prefix_text + " ".join(a[0] for a in selected)).strip()
        chunk_items = list(dict.fromkeys(a[1] for a in selected))
        all_aliases = [ex for a in selected for ex in a[3]]
        has_list = any(a[2] for a in selected)
        contains_eq = any((a[1].content_type or "").lower() == "equation" for a in selected)
        keep_short = contains_eq or all(a[4] for a in selected)
        loc_tag = _format_location_tag(chunk_items)

        chunk_dict = _make_chunk_dict(
            text=chunk_text,
            embed_text=_build_embed_text(
                document_title,
                section_path,
                chunk_text,
                location_tag=loc_tag,
                strategy_name=strategy_name,
                extra_aliases=all_aliases,
            ),
            section_path=section_path,
            heading_level=heading_level,
            content_type="list" if (has_list and all(a[2] for a in selected)) else "paragraph",
            items=chunk_items,
            strategy_name=strategy_name,
        )
        if keep_short:
            chunk_dict["_keep_short"] = True
        chunks.append(chunk_dict)

        if idx < len(atoms):
            overlap_count = 0
            overlap_tokens = 0
            max_overlap = max(25, int(TARGET_REAL_TOKENS * 0.12))
            for back in range(1, min(3, len(selected))):
                cand = selected[-back]
                if cand[2]:
                    break
                t = count_real_tokens(cand[0])
                if overlap_tokens + t <= max_overlap:
                    overlap_tokens += t
                    overlap_count += 1
                else:
                    break
            if overlap_count > 0:
                idx -= overlap_count

    return chunks


_SUBHEADING_L3_RE = re.compile(
    r"^(?:example(?:s)?|working|diagram(?:s)?|advantage(?:s)?|disadvantage(?:s)?|limitation(?:s)?|application(?:s)?|syntax|note)\s*:?$",
    re.IGNORECASE,
)


def _heading_level_of(item: DocumentContent) -> int:
    content = item.content if isinstance(item.content, dict) else {}
    source = item.source if isinstance(item.source, dict) else {}
    lvl = content.get("heading_level") or source.get("heading_level")
    txt = _extract_text_from_item(item)
    if lvl in (1, 2, 3):
        if int(lvl) == 2 and _SUBHEADING_L3_RE.match(txt):
            return 3
        return int(lvl)
    if re.match(r"^(?:Q\d+[.)]|MODULE\s+\d+)\b", txt, re.IGNORECASE):
        return 1
    if _SUBHEADING_L3_RE.match(txt):
        return 3
    return 2


def _parent_section_key(section_path: str) -> str:
    parts = [p.strip() for p in section_path.split(" > ") if p.strip()]
    if len(parts) >= 2:
        return f"{parts[0]} > {parts[1]}"
    return section_path


def _emit_atomic_chunk(
    item: DocumentContent,
    *,
    content_type: str,
    text: str,
    document_title: str,
    section_path: str,
    heading_level: int | None,
    strategy_name: str,
    embed_enabled: bool = True,
) -> dict[str, Any]:
    loc_tag = _format_location_tag([item])
    content_dict = item.content if isinstance(item.content, dict) else {}
    extra_aliases: list[str] = []
    if content_dict.get("plain_text_alias"):
        alias_str = str(content_dict["plain_text_alias"])
        extra_aliases.append(alias_str)
        extra_aliases.extend(expand_search_aliases(alias_str))
    embed_txt = (
        _build_embed_text(
            document_title,
            section_path,
            text,
            location_tag=loc_tag,
            strategy_name=strategy_name,
            extra_aliases=extra_aliases,
        )
        if embed_enabled
        else ""
    )
    ch = _make_chunk_dict(
        text=text,
        embed_text=embed_txt,
        section_path=section_path,
        heading_level=heading_level,
        content_type=content_type,
        items=[item],
        strategy_name=strategy_name,
    )
    ch["_keep_short"] = True
    return ch


def chunk_document_content(
    items: Sequence[DocumentContent],
    *,
    document_title: str,
    strategy_name: str = STRATEGY_NAME,
    doc_version: int = 1,
    owner_id: uuid.UUID | None = None,
    include_parents: bool = False,
) -> list[dict[str, Any]]:
    if not items:
        return []
    if len({item.document_id for item in items}) > 1:
        raise ValueError("Chunking input must belong to exactly one document.")

    ordered_items = sorted(items, key=lambda item: item.content_order)

    l1_heading: str | None = None
    l2_heading: str | None = None
    l3_heading: str | None = None

    child_chunks: list[dict[str, Any]] = []
    prose_buffer: list[tuple[DocumentContent, str]] = []
    buf_section_path = "root"
    buf_heading_level: int | None = None

    # Track table chunks per table_group_key for hierarchical_v3 parent-table linkage
    table_parents: list[dict[str, Any]] = []
    active_table_parent_id: uuid.UUID | None = None

    def _current_section() -> tuple[str, int | None]:
        parts = [p for p in (l1_heading, l2_heading, l3_heading) if p]
        if not parts:
            return "root", None
        return " > ".join(parts), len(parts)

    def _flush_prose() -> None:
        nonlocal prose_buffer
        if not prose_buffer:
            return
        emitted = _emit_prose_and_list_chunks(
            prose_buffer,
            document_title=document_title,
            section_path=buf_section_path,
            heading_level=buf_heading_level,
            strategy_name=strategy_name,
        )
        child_chunks.extend(emitted)
        prose_buffer = []

    xlsx_rows_count = sum(1 for it in ordered_items if (it.content_type or "").lower() == "row")
    large_xlsx_sheet = xlsx_rows_count > MAX_ATOMIC_XLSX_ROWS
    xlsx_row_batch: list[tuple[DocumentContent, str]] = []

    def _flush_xlsx_row_batch() -> None:
        nonlocal xlsx_row_batch
        if not xlsx_row_batch:
            return
        batch_text = "\n".join(txt for _, txt in xlsx_row_batch)
        batch_items = [it for it, _ in xlsx_row_batch]
        loc_tag = _format_location_tag(batch_items)
        sec_path, h_lvl = _current_section()
        ch = _make_chunk_dict(
            text=batch_text,
            embed_text=_build_embed_text(
                document_title,
                sec_path,
                batch_text,
                location_tag=loc_tag,
                strategy_name=strategy_name,
            ),
            section_path=sec_path,
            heading_level=h_lvl,
            content_type="table_row",
            items=batch_items,
            strategy_name=strategy_name,
        )
        ch["_keep_short"] = True
        if active_table_parent_id:
            ch["parent_chunk_id"] = active_table_parent_id
        child_chunks.append(ch)
        xlsx_row_batch = []

    for idx_item, item in enumerate(ordered_items):
        ctype = (item.content_type or "").lower()

        if ctype in ("heading", "title", "slide_title", "worksheet", "sheet"):
            _flush_prose()
            _flush_xlsx_row_batch()
            active_table_parent_id = None
            content_dict = item.content if isinstance(item.content, dict) else {}
            if ctype in ("worksheet", "sheet") and content_dict.get("name"):
                htext = f"Sheet {content_dict['name']}"
            else:
                htext = _extract_text_from_item(item)
            if not htext:
                continue
            lvl = 1 if ctype in ("title", "slide_title", "worksheet", "sheet") else _heading_level_of(item)
            if lvl == 1:
                l1_heading = htext
                l2_heading = None
                l3_heading = None
            elif lvl == 3 and l2_heading and not _SUBHEADING_L3_RE.match(l2_heading):
                l3_heading = htext
            else:
                l2_heading = htext
                l3_heading = None
            buf_section_path, buf_heading_level = _current_section()
            continue

        section_path, heading_level = _current_section()

        if ctype == "table":
            _flush_prose()
            _flush_xlsx_row_batch()
            active_table_parent_id = None
            tbl_chunks = _emit_table_chunks(
                item,
                document_title=document_title,
                section_path=section_path,
                heading_level=heading_level,
                strategy_name=strategy_name,
            )
            content_dict = item.content if isinstance(item.content, dict) else {}
            next_is_row = (
                idx_item + 1 < len(ordered_items)
                and (ordered_items[idx_item + 1].content_type or "").lower() in ("table_row", "row")
            )
            lin_rows = content_dict.get("linearized_rows") or []

            # Build whole-table parent context when in hierarchical_v3 + include_parents
            if strategy_name == "hierarchical_v3" and include_parents and tbl_chunks:
                full_tbl_body = "\n".join(c["text"] for c in tbl_chunks)
                # Cap parent text cleanly at PARENT_MAX_REAL_TOKENS
                while count_real_tokens(full_tbl_body) > PARENT_MAX_REAL_TOKENS and "\n" in full_tbl_body:
                    full_tbl_body = full_tbl_body.rsplit("\n", 1)[0]
                t_parent_id = uuid.uuid4()
                active_table_parent_id = t_parent_id
                loc_tag = _format_location_tag([item])
                p_dict = _make_chunk_dict(
                    text=full_tbl_body,
                    embed_text=_build_embed_text(
                        document_title,
                        section_path,
                        full_tbl_body,
                        location_tag=loc_tag,
                        strategy_name=strategy_name,
                    ),
                    section_path=section_path,
                    heading_level=heading_level,
                    content_type="table_parent",
                    items=[item],
                    strategy_name=strategy_name,
                    is_parent=True,
                    chunk_id=t_parent_id,
                )
                p_dict["doc_id"] = items[0].document_id
                p_dict["owner_id"] = owner_id
                p_dict["doc_version"] = doc_version
                table_parents.append(p_dict)
                for tc in tbl_chunks:
                    tc["parent_chunk_id"] = t_parent_id

            child_chunks.extend(tbl_chunks)

            # For extractors (like DOCX) that embed linearized_rows on table without sibling table_row items:
            if (
                strategy_name == "hierarchical_v3"
                and include_parents
                and lin_rows
                and not next_is_row
            ):
                caption = clean_extracted_text(str(content_dict.get("caption") or ""))
                for lin in lin_rows:
                    row_txt = f"{caption} | {lin}" if caption else lin
                    rc = _emit_atomic_chunk(
                        item,
                        content_type="table_row",
                        text=row_txt,
                        document_title=document_title,
                        section_path=section_path,
                        heading_level=heading_level,
                        strategy_name=strategy_name,
                    )
                    if active_table_parent_id:
                        rc["parent_chunk_id"] = active_table_parent_id
                    child_chunks.append(rc)
            continue

        if ctype in ("table_row", "row"):
            _flush_prose()
            row_txt = _extract_text_from_item(item)
            if not row_txt:
                continue
            if ctype == "row" and large_xlsx_sheet:
                xlsx_row_batch.append((item, row_txt))
                if len(xlsx_row_batch) >= XLSX_ROW_GROUP_SIZE:
                    _flush_xlsx_row_batch()
            else:
                rc = _emit_atomic_chunk(
                    item,
                    content_type="table_row",
                    text=row_txt,
                    document_title=document_title,
                    section_path=section_path,
                    heading_level=heading_level,
                    strategy_name=strategy_name,
                )
                if active_table_parent_id:
                    rc["parent_chunk_id"] = active_table_parent_id
                child_chunks.append(rc)
            continue

        _flush_xlsx_row_batch()
        active_table_parent_id = None

        if ctype in ("kpi", "chart_series", "chart_reference", "speaker_notes"):
            _flush_prose()
            atomic_txt = _extract_text_from_item(item)
            if atomic_txt:
                mapped_type = "chart_series" if ctype == "chart_reference" else ctype
                child_chunks.append(
                    _emit_atomic_chunk(
                        item,
                        content_type=mapped_type,
                        text=atomic_txt,
                        document_title=document_title,
                        section_path=section_path,
                        heading_level=heading_level,
                        strategy_name=strategy_name,
                    )
                )
            continue

        if ctype == "footnote":
            _flush_prose()
            fn_txt = _extract_text_from_item(item)
            if fn_txt:
                child_chunks.append(
                    _emit_atomic_chunk(
                        item,
                        content_type="footnote",
                        text=fn_txt,
                        document_title=document_title,
                        section_path=section_path,
                        heading_level=heading_level,
                        strategy_name=strategy_name,
                        embed_enabled=False,  # unattached footnotes stay out of embed_text
                    )
                )
            continue

        if ctype == "figure_description":
            _flush_prose()
            fd_txt = _extract_text_from_item(item)
            if fd_txt:
                child_chunks.append(
                    _emit_atomic_chunk(
                        item,
                        content_type="figure_description",
                        text=fd_txt,
                        document_title=document_title,
                        section_path=section_path,
                        heading_level=heading_level,
                        strategy_name=strategy_name,
                    )
                )
            continue

        if ctype == "code":
            _flush_prose()
            code_text = _extract_text_from_item(item)
            if code_text:
                loc_tag = _format_location_tag([item])
                child_chunks.append(
                    _make_chunk_dict(
                        text=code_text,
                        embed_text=_build_embed_text(document_title, section_path, code_text, location_tag=loc_tag, strategy_name=strategy_name),
                        section_path=section_path,
                        heading_level=heading_level,
                        content_type="code",
                        items=[item],
                        strategy_name=strategy_name,
                    )
                )
            continue

        if ctype in ("figure", "image_reference", "chart", "diagram", "diagram_reference"):
            _flush_prose()
            content = item.content if isinstance(item.content, dict) else {}
            desc = clean_extracted_text(str(content.get("description") or ""))
            alt = clean_extracted_text(str(content.get("alt_text") or ""))
            fig_text = _extract_text_from_item(item)
            display_text = fig_text or alt or desc
            if not display_text:
                continue
            loc_tag = _format_location_tag([item])
            if desc:
                embed_txt = _build_embed_text(document_title, section_path, desc, location_tag=loc_tag, strategy_name=strategy_name)
            elif content.get("exclude_from_embed") or content.get("is_ascii_diagram"):
                embed_txt = ""
            elif alt:
                embed_txt = _build_embed_text(document_title, section_path, alt, location_tag=loc_tag, strategy_name=strategy_name)
            else:
                embed_txt = _build_embed_text(document_title, section_path, display_text, location_tag=loc_tag, strategy_name=strategy_name)
            child_chunks.append(
                _make_chunk_dict(
                    text=display_text,
                    embed_text=embed_txt,
                    section_path=section_path,
                    heading_level=heading_level,
                    content_type="figure",
                    items=[item],
                    strategy_name=strategy_name,
                )
            )
            continue

        # Prose / list_item / ocr_text / equation / caption
        item_text = _extract_text_from_item(item)
        if not item_text:
            continue
        if prose_buffer and buf_section_path != section_path:
            _flush_prose()
        buf_section_path = section_path
        buf_heading_level = heading_level
        prose_buffer.append((item, item_text))

    _flush_prose()
    _flush_xlsx_row_batch()

    # Quality filters & deduplication
    seen_hashes: set[str] = set()
    filtered_children: list[dict[str, Any]] = []
    for ch in child_chunks:
        keep_short = bool(ch.pop("_keep_short", False))
        if ch["has_noise_ratio"] > MAX_NOISE_RATIO:
            continue
        if (
            not keep_short
            and ch["content_type"] == "paragraph"
            and ch["token_count_real"] < MIN_QUALITY_TOKENS
            and len(child_chunks) > 1
        ):
            same_sec = sum(1 for c in child_chunks if c["section_path"] == ch["section_path"])
            if same_sec > 1:
                continue
        norm_hash = hashlib.sha256(
            re.sub(r"\s+", " ", f"{ch['content_type']}::{ch['text'].lower()}").strip().encode("utf-8")
        ).hexdigest()
        if norm_hash in seen_hashes:
            continue
        seen_hashes.add(norm_hash)
        ch["doc_id"] = items[0].document_id
        ch["owner_id"] = owner_id
        ch["doc_version"] = doc_version
        filtered_children.append(ch)

    if not include_parents:
        return filtered_children

    # Build parent section chunks for children that don't already have a table_parent
    parents: list[dict[str, Any]] = list(table_parents)
    by_section: dict[str, list[dict[str, Any]]] = {}
    for ch in filtered_children:
        if ch.get("parent_chunk_id") is not None:
            continue
        by_section.setdefault(_parent_section_key(ch["section_path"]), []).append(ch)

    for sec_path, sec_children in by_section.items():
        combined_parts: list[str] = []
        running_tokens = 0
        for ch in sec_children:
            if ch["content_type"] in ("figure", "footnote") and not ch["embed_text"]:
                continue
            t = ch["token_count_real"]
            if combined_parts and running_tokens + t > PARENT_MAX_REAL_TOKENS:
                break
            combined_parts.append(ch["text"])
            running_tokens += t

        parent_text = "\n\n".join(combined_parts).strip() or sec_children[0]["text"]
        parent_id = uuid.uuid4()
        pages = [
            p
            for ch in sec_children
            for p in (ch.get("page_start"), ch.get("page_end"))
            if p is not None
        ]
        all_elem_ids = [
            eid for ch in sec_children for eid in (ch.get("element_ids") or [])
        ]
        parent_tok = count_real_tokens(parent_text)
        parents.append(
            {
                "id": parent_id,
                "doc_id": items[0].document_id,
                "owner_id": owner_id,
                "doc_version": doc_version,
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
                "section_path": sec_path,
                "heading_level": sec_children[0].get("heading_level"),
                "content_type": "section_parent",
                "text": parent_text,
                "embed_text": _build_embed_text(document_title, sec_path, parent_text, strategy_name=strategy_name),
                "token_count": parent_tok,
                "token_count_real": parent_tok,
                "has_noise_ratio": compute_noise_ratio(parent_text),
                "element_ids": list(dict.fromkeys(all_elem_ids)),
                "strategy": strategy_name,
                "is_parent": True,
                "parent_chunk_id": None,
            }
        )
        for ch in sec_children:
            ch["parent_chunk_id"] = parent_id

    return parents + filtered_children


def build_chunks_for_document(
    db: Session,
    document_id: uuid.UUID,
    *,
    strategy_name: str = STRATEGY_NAME,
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
        include_parents=True,
    )
    chunk_records: list[Chunk] = []
    for chunk in content_chunks:
        chunk_record = Chunk(
            id=chunk["id"],
            doc_id=document_id,
            doc_version=chunk["doc_version"],
            owner_id=chunk.get("owner_id"),
            page_start=chunk.get("page_start"),
            page_end=chunk.get("page_end"),
            section_path=chunk["section_path"],
            heading_level=chunk.get("heading_level"),
            content_type=chunk["content_type"],
            text=chunk["text"],
            embed_text=chunk["embed_text"],
            token_count=chunk["token_count"],
            token_count_real=chunk["token_count_real"],
            has_noise_ratio=chunk["has_noise_ratio"],
            element_ids=chunk.get("element_ids") or [],
            strategy=chunk.get("strategy") or strategy_name,
            is_parent=bool(chunk.get("is_parent", False)),
            parent_chunk_id=chunk.get("parent_chunk_id"),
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
    strategy_name: str = STRATEGY_NAME,
) -> list[Chunk]:
    """Replace one document version's chunks and populate hybrid simple+english tsvector."""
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

    # Populate Chunk.tsv in PostgreSQL with combined 'simple' + 'english' config over aliased embed_text/text
    dialect_name = getattr(getattr(getattr(db, "bind", None), "dialect", None), "name", None)
    if dialect_name == "postgresql":
        source_expr = func.coalesce(func.nullif(Chunk.embed_text, ""), Chunk.text)
        hybrid_tsv = func.to_tsvector("simple", source_expr).op("||")(
            func.to_tsvector("english", source_expr)
        )
        db.execute(
            update(Chunk)
            .where(Chunk.doc_id == document_id, Chunk.doc_version == doc_version)
            .values(tsv=hybrid_tsv)
        )
    return chunk_records
