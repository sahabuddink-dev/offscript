"""Structure-preserving DOCX extractor (M3): body order, heading levels, lists, merged-cell tables, text boxes, footnotes, unique headers/footers, and images."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from app.services.document_processing.base import (
    DroppedItem,
    ExtractedItem,
    ExtractedItemList,
    ProcessingError,
)
from app.services.document_processing.cleaner import clean_extracted_text
from app.services.document_processing.vision import (
    describe_image,
    should_describe_image,
    vision_enabled,
)

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_HEADING_STYLE_RE = re.compile(r"heading\s+(\d+)", re.IGNORECASE)
_PAGE_FIELD_ONLY_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE)


def _heading_level_from_style(style_name: str) -> int | None:
    lower = style_name.strip().lower()
    if lower in ("title", "subtitle"):
        return 1 if lower == "title" else 2
    m = _HEADING_STYLE_RE.search(lower)
    if m:
        return min(int(m.group(1)), 4)
    if lower.startswith("heading"):
        return 1
    return None


def _is_list_paragraph(paragraph: Any, style_name: str) -> bool:
    if style_name.strip().lower().startswith("list"):
        return True
    p_pr = getattr(paragraph._element, "pPr", None)
    if p_pr is not None and getattr(p_pr, "numPr", None) is not None:
        return True
    return False


def _extract_docx_table_matrix(table: Any) -> tuple[list[str], list[list[str]], list[str]]:
    """Extract cleaned 2D table rows, preserving merged cell text and linearising rows."""
    matrix: list[list[str]] = []
    for row in table.rows:
        row_vals: list[str] = []
        seen_tcs: dict[int, str] = {}
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tcs:
                # Horizontal merge spans multiple logical columns; reuse cleaned value cleanly
                row_vals.append(seen_tcs[tc_id])
            else:
                txt = clean_extracted_text(" ".join(cell.text.split()))
                seen_tcs[tc_id] = txt
                row_vals.append(txt)
        if any(cell for cell in row_vals):
            matrix.append(row_vals)
    if not matrix:
        return [], [], []
    headers = matrix[0]
    data_rows = matrix[1:]
    linearized_rows: list[str] = []
    for r in data_rows:
        pairs = []
        for idx, val in enumerate(r):
            if not val:
                continue
            hdr = headers[idx] if idx < len(headers) and headers[idx] else f"Column {idx + 1}"
            pairs.append(f"{hdr}: {val}")
        if pairs:
            linearized_rows.append(" | ".join(pairs))
    return headers, data_rows, linearized_rows


def _extract_docx_footnotes(document: Any) -> list[str]:
    """Read real footnotes from word/footnotes.xml, ignoring separator templates."""
    notes: list[str] = []
    try:
        pkg = document.part.package
        for part in pkg.parts:
            if str(getattr(part, "partname", "")).lower().endswith("/footnotes.xml"):
                root = ET.fromstring(part.blob)
                for fn in root.findall(f".//{_W_NS}footnote"):
                    fn_type = fn.attrib.get(f"{_W_NS}type", "")
                    fn_id = fn.attrib.get(f"{_W_NS}id", "")
                    if fn_type in ("separator", "continuationSeparator") or fn_id in ("-1", "0"):
                        continue
                    runs = [t.text for t in fn.findall(f".//{_W_NS}t") if t.text]
                    text = clean_extracted_text("".join(runs))
                    if text:
                        notes.append(f"({fn_id}) {text}" if fn_id else text)
    except Exception:
        pass
    return notes


def _extract_docx_textbox_paragraphs(block: Any) -> list[str]:
    """Extract paragraph strings from DrawingML/VML text boxes attached inside a paragraph."""
    texts: list[str] = []
    try:
        for txbx in block._element.findall(f".//{_W_NS}txbxContent"):
            for p in txbx.findall(f".//{_W_NS}p"):
                runs = [t.text for t in p.findall(f".//{_W_NS}t") if t.text]
                cleaned = clean_extracted_text("".join(runs))
                if cleaned:
                    texts.append(cleaned)
    except Exception:
        pass
    return texts


def _extract_unique_headers_footers(
    document: Any,
    dropped_out: list[DroppedItem],
) -> list[ExtractedItem]:
    """Keep unique informative header/footer lines; drop repeated or page-number boilerplate."""
    header_entries: list[tuple[int, str, str]] = []
    for sec_idx, section in enumerate(document.sections, start=1):
        for kind, part in (("header", section.header), ("footer", section.footer)):
            try:
                if getattr(part, "is_linked_to_previous", False) and sec_idx > 1:
                    continue
                lines = [clean_extracted_text(p.text) for p in part.paragraphs if p.text and p.text.strip()]
                text = " | ".join(ln for ln in lines if ln)
                if text:
                    header_entries.append((sec_idx, kind, text))
            except Exception:
                continue

    counts: dict[str, int] = {}
    for _, _, txt in header_entries:
        norm = txt.lower()
        counts[norm] = counts.get(norm, 0) + 1

    kept: list[ExtractedItem] = []
    seen_unique: set[str] = set()
    for sec_idx, kind, txt in header_entries:
        norm = txt.lower()
        if _PAGE_FIELD_ONLY_RE.match(txt) or (len(document.sections) > 1 and counts.get(norm, 0) > 1):
            dropped_out.append(
                DroppedItem(
                    reason=f"repeated_{kind}",
                    content_type="text",
                    text_preview=txt,
                )
            )
            continue
        if norm in seen_unique:
            continue
        seen_unique.add(norm)
        kept.append(
            ExtractedItem(
                content_type="paragraph",
                content={"text": txt},
                source={"parser": "python-docx", "layout": f"section_{kind}", "section": sec_idx},
            )
        )
    return kept


def extract_docx(file_path: Path) -> ExtractedItemList:
    try:
        from docx import Document as WordDocument
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as error:
        raise ProcessingError("DOCX processing requires python-docx.") from error
    try:
        if file_path.stat().st_size == 0:
            raise ProcessingError("The DOCX file is empty (0 bytes).")
        document = WordDocument(file_path)
    except ProcessingError:
        raise
    except Exception as error:
        raise ProcessingError("The DOCX file is corrupted or could not be opened.") from error

    items: ExtractedItemList = ExtractedItemList()
    paragraph_index = 0
    table_index = 0
    seen_text_boxes: set[str] = set()

    for block in document.iter_inner_content():
        try:
            if isinstance(block, Paragraph):
                paragraph_index += 1
                style = block.style.name if block.style else "Normal"
                heading_level = _heading_level_from_style(style)
                cleaned = clean_extracted_text(block.text)
                if cleaned:
                    if heading_level is not None:
                        items.append(
                            ExtractedItem(
                                content_type="heading",
                                content={"text": cleaned, "heading_level": heading_level},
                                source={
                                    "parser": "python-docx",
                                    "paragraph_index": paragraph_index,
                                    "style": style,
                                },
                            )
                        )
                    elif _is_list_paragraph(block, style):
                        items.append(
                            ExtractedItem(
                                content_type="list_item",
                                content={"text": cleaned},
                                source={
                                    "parser": "python-docx",
                                    "paragraph_index": paragraph_index,
                                    "style": style,
                                },
                            )
                        )
                    else:
                        items.append(
                            ExtractedItem(
                                content_type="paragraph",
                                content={"text": cleaned},
                                source={
                                    "parser": "python-docx",
                                    "paragraph_index": paragraph_index,
                                    "style": style,
                                },
                            )
                        )

                for tbox_txt in _extract_docx_textbox_paragraphs(block):
                    if tbox_txt and tbox_txt != cleaned and tbox_txt not in seen_text_boxes:
                        seen_text_boxes.add(tbox_txt)
                        items.append(
                            ExtractedItem(
                                content_type="paragraph",
                                content={"text": tbox_txt},
                                source={"parser": "python-docx", "layout": "textbox", "paragraph_index": paragraph_index},
                            )
                        )
                continue

            table_index += 1
            if not isinstance(block, Table):
                continue
            headers, data_rows, linearized_rows = _extract_docx_table_matrix(block)
            if headers or data_rows:
                items.append(
                    ExtractedItem(
                        content_type="table",
                        content={
                            "headers": headers,
                            "rows": data_rows,
                            "linearized_rows": linearized_rows,
                            "row_count": 1 + len(data_rows),
                            "column_count": max([len(headers)] + [len(r) for r in data_rows], default=0),
                        },
                        source={"parser": "python-docx", "table_index": table_index},
                    )
                )
        except Exception as block_err:
            items.warnings.append(f"DOCX block skipped due to extraction error: {block_err}")
            items.dropped_items.append(
                DroppedItem(reason="block_error", content_type="docx_block", text_preview=str(block_err))
            )

    # Footnotes from word/footnotes.xml
    for fn_txt in _extract_docx_footnotes(document):
        items.append(
            ExtractedItem(
                content_type="footnote",
                content={"text": fn_txt},
                source={"parser": "python-docx", "layout": "footnote"},
            )
        )

    # Unique non-boilerplate headers/footers (drops repeated boilerplate)
    items.extend(_extract_unique_headers_footers(document, items.dropped_items))

    # Inline images with alt text + Vision (SHA-256 cached)
    described_images = 0
    seen_img_hashes: set[str] = set()
    for image_index, shape in enumerate(document.inline_shapes, start=1):
        try:
            inline = shape._inline
            doc_pr = getattr(inline, "docPr", None)
            alt_text = ""
            if doc_pr is not None:
                alt_text = clean_extracted_text(
                    doc_pr.attrib.get("descr", "") or doc_pr.attrib.get("title", "")
                )

            blip = inline.graphic.graphicData.pic.blipFill.blip
            relationship_id = blip.embed
            image_part = document.part.related_parts[relationship_id]
            width, height = image_part.image.px_width, image_part.image.px_height
            img_hash = hashlib.sha256(image_part.blob).hexdigest()[:16]
            content: dict[str, Any] = {
                "reference": f"docx-image-{image_index}",
                "image_hash": img_hash,
            }
            if alt_text:
                content["alt_text"] = alt_text

            if (
                img_hash not in seen_img_hashes
                and vision_enabled()
                and should_describe_image(width, height, described_images)
            ):
                seen_img_hashes.add(img_hash)
                described_images += 1
                description = describe_image(image_part.blob, image_part.content_type)
                if description:
                    content["description"] = f"[AI-generated] {description}"
                    items.append(
                        ExtractedItem(
                            content_type="figure_description",
                            content={
                                "text": f"[AI-generated] {description}",
                                "reference": content["reference"],
                                "ai_generated": True,
                                "exclude_from_citation_default": True,
                            },
                            source={"parser": "python-docx", "relationship_id": relationship_id},
                        )
                    )

            items.append(
                ExtractedItem(
                    content_type="image_reference",
                    content=content,
                    source={
                        "parser": "python-docx",
                        "relationship_id": relationship_id,
                        "dimensions": {"width": width, "height": height},
                    },
                )
            )
        except Exception as img_err:
            items.warnings.append(f"DOCX image #{image_index} skipped: {img_err}")
    return items
