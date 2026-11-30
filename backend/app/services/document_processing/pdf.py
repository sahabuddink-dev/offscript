"""Structure-preserving PDF extractor (Phase 1).

Uses PyMuPDF ``get_text("dict")`` with font-size, bold, and monospace analysis,
Q&A-style heading detection, text cleaning, ASCII diagram / code block detection,
table extraction, OCR fallback, and optional Gemini Vision descriptions.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from app.services.document_processing.base import (
    ExtractedItem,
    ProcessingError,
)
from app.services.document_processing.cleaner import (
    BULLET_GLYPHS,
    clean_extracted_text,
)
from app.services.document_processing.ocr import recognize_page
from app.services.document_processing.vision import (
    describe_ascii_diagram,
    describe_image,
    should_describe_image,
    vision_enabled,
)

_QA_HEADING_RE = re.compile(r"^Q\d+[.)]\s+\S+", re.IGNORECASE)
_MODULE_HEADING_RE = re.compile(r"^MODULE\s+\d+\b", re.IGNORECASE)
_KNOWN_L2_LABEL_RE = re.compile(
    r"^(?:\d+[.)]\s+|[A-Z][.)]\s+)?("
    r"Definition|Characteristics|Types(?:\s+of\s+[^:]+)?|"
    r"Working(?:\s+of\s+[^:]+)?|Example|Conclusion|Diagram|"
    r"Architecture(?:\s+Diagram)?|Main\s+Components|Benefits(?:\s+of\s+[^:]+)?|"
    r"Advantages|Limitations?|Major\s+Issues\s+and\s+Challenges|"
    r"Need\s+for\s+IPC|Message[- ]Passing\s+Mechanism|Stub\s+Creation|"
    r"Difference\s+Between\s+.+|Models\s+of\s+Distributed\s+Computing|"
    r"Components\s+of\s+.+|Easy\s+Way\s+to\s+Remember"
    r")\s*:?$",
    re.IGNORECASE,
)

_LIST_ITEM_RE = re.compile(
    rf"^(?:[{re.escape(BULLET_GLYPHS)}\-]\s+\S+|(?:\d+|[a-zA-Z])[.)]\s+\S+)"
)
_STANDALONE_BULLET_RE = re.compile(rf"^\s*[{re.escape(BULLET_GLYPHS)}]+\s*$")
_ORPHAN_NUM_RE = re.compile(r"^\s*\d+\.\s*$")

# ASCII diagram detection patterns
_DIAGRAM_CONNECTOR_RE = re.compile(
    r"(?:-{3,}>|<-{3,}|\+-{2,}\+|={3,}>|<={3,}|^\s*[|\\\/v^]\s*$|\|\s+.*\s+\|)"
)


def _is_diagram_line(text: str, is_mono: bool) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if _DIAGRAM_CONNECTOR_RE.search(stripped):
        return True
    if is_mono and ("|" in stripped or "+--" in stripped or "---" in stripped):
        return True
    if re.match(r"^[\\/\s]+$", stripped) and ("\\" in stripped or "/" in stripped):
        return True
    return False


def _detect_body_font_size(document: Any) -> float:
    """Estimate the body font size across the document by character count."""
    counts: Counter[float] = Counter()
    for page in document:
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    if len(txt) > 3 and not _STANDALONE_BULLET_RE.match(txt):
                        size = round(float(span.get("size", 11.0)), 1)
                        counts[size] += len(txt)
    if not counts:
        return 11.5
    return counts.most_common(1)[0][0]


def _bbox_inside_any(
    bbox: tuple[float, float, float, float] | list[float] | None,
    table_bboxes: list[tuple[float, float, float, float]],
) -> bool:
    if not bbox or not table_bboxes:
        return False
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if tx0 - 2 <= cx <= tx1 + 2 and ty0 - 2 <= cy <= ty1 + 2:
            return True
    return False


def _extract_page_lines(page: Any) -> list[dict[str, Any]]:
    """Extract ordered line dictionaries with font metadata from a PyMuPDF page."""
    lines_out: list[dict[str, Any]] = []
    for block_idx, block in enumerate(page.get_text("dict").get("blocks", [])):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            raw_text = "".join(s.get("text", "") for s in spans)
            stripped = raw_text.strip()
            if not stripped:
                continue
            if _STANDALONE_BULLET_RE.match(stripped) or _ORPHAN_NUM_RE.match(stripped):
                continue

            non_empty_spans = [s for s in spans if s.get("text", "").strip()]
            if not non_empty_spans:
                continue

            max_size = max(round(float(s.get("size", 11.0)), 1) for s in non_empty_spans)
            is_bold = any(
                bool(int(s.get("flags", 0)) & 16)
                or "bold" in str(s.get("font", "")).lower()
                for s in non_empty_spans
            )
            is_mono = all(
                bool(int(s.get("flags", 0)) & 8)
                or any(
                    k in str(s.get("font", "")).lower()
                    for k in ("mono", "courier", "consolas", "menlo")
                )
                for s in non_empty_spans
            )
            lines_out.append(
                {
                    "block_idx": block_idx,
                    "text": raw_text.rstrip(),
                    "stripped": stripped,
                    "size": max_size,
                    "is_bold": is_bold,
                    "is_mono": is_mono,
                    "bbox": line.get("bbox") or block.get("bbox"),
                }
            )
    return lines_out


def _extract_borderless_table_rows(group: list[dict[str, Any]]) -> list[list[str]]:
    """Cluster a list of multi-column lines into table rows by y-bands and x-columns."""
    if not group:
        return []
    # Sort top-to-bottom, then left-to-right
    sorted_lines = sorted(group, key=lambda g: (round(g["bbox"][1], 1), round(g["bbox"][0], 1)))

    # Cluster x0 positions into columns (tolerance 35pt)
    x_centers: list[float] = []
    for ln in sorted_lines:
        x0 = float(ln["bbox"][0])
        if not any(abs(x0 - c) <= 35.0 for c in x_centers):
            x_centers.append(x0)
    x_centers.sort()
    if len(x_centers) < 2:
        return []

    def _col_idx(x0: float) -> int:
        return min(range(len(x_centers)), key=lambda idx: abs(x_centers[idx] - x0))

    # Group lines into y-bands (tolerance 6pt)
    bands: list[list[dict[str, Any]]] = []
    for ln in sorted_lines:
        y0 = float(ln["bbox"][1])
        if not bands or abs(y0 - float(bands[-1][0]["bbox"][1])) > 6.0:
            bands.append([ln])
        else:
            bands[-1].append(ln)

    rows: list[list[str]] = []
    for band in bands:
        cols_in_band = {_col_idx(float(ln["bbox"][0])) for ln in band}
        if len(cols_in_band) >= 2 or not rows:
            row = [""] * len(x_centers)
            for ln in band:
                c = _col_idx(float(ln["bbox"][0]))
                txt = clean_extracted_text(ln["stripped"])
                row[c] = f"{row[c]} {txt}".strip() if row[c] else txt
            rows.append(row)
        else:
            # Wrapped cell text continuation on next line in single column
            for ln in band:
                c = _col_idx(float(ln["bbox"][0]))
                txt = clean_extracted_text(ln["stripped"])
                if txt:
                    rows[-1][c] = f"{rows[-1][c]} {txt}".strip() if rows[-1][c] else txt
    # Filter completely empty rows
    return [r for r in rows if any(cell.strip() for cell in r)]


def _is_multi_column_line(idx: int, page_lines: list[dict[str, Any]]) -> bool:
    """Return True if line[idx] shares a y-band with another line at a distinct x0."""
    ln = page_lines[idx]
    if not ln.get("bbox"):
        return False
    x0, y0 = float(ln["bbox"][0]), float(ln["bbox"][1])
    for k in range(max(0, idx - 8), min(len(page_lines), idx + 9)):
        if k == idx or not page_lines[k].get("bbox"):
            continue
        ox0, oy0 = float(page_lines[k]["bbox"][0]), float(page_lines[k]["bbox"][1])
        if abs(y0 - oy0) <= 6.0 and abs(x0 - ox0) >= 45.0:
            return True
    return False


def _classify_heading_level(text: str, font_size: float, is_bold: bool, body_size: float) -> int | None:
    """Return heading level (1 or 2) if text is a heading, else None."""
    clean = clean_extracted_text(text)
    if not clean:
        return None
    if _QA_HEADING_RE.match(clean) or _MODULE_HEADING_RE.match(clean):
        return 1
    if _KNOWN_L2_LABEL_RE.match(clean):
        return 2
    if font_size >= body_size * 1.32 and len(clean.split()) <= 25:
        return 1
    if font_size >= body_size * 1.12 and len(clean.split()) <= 18:
        return 2
    if is_bold and len(clean.split()) <= 10 and not clean.endswith("."):
        return 2
    return None


def extract_pdf(file_path: Path) -> list[ExtractedItem]:
    try:
        import pymupdf
    except ImportError as error:
        raise ProcessingError("PDF processing requires PyMuPDF.") from error

    try:
        document = pymupdf.open(file_path)
    except Exception as error:
        raise ProcessingError("The PDF is corrupted or could not be opened.") from error

    items: list[ExtractedItem] = []
    described_images = 0
    try:
        body_size = _detect_body_font_size(document)

        for page_index, page in enumerate(document):
            page_number = page_index + 1
            page_text_found = False

            # Detect tables first so we can avoid duplicating table cells as prose
            try:
                tables = page.find_tables().tables
            except (AttributeError, RuntimeError):
                tables = []
            table_bboxes = [
                tuple(getattr(t, "bbox", ()))
                for t in tables
                if getattr(t, "bbox", None) and len(getattr(t, "bbox", ())) == 4
            ]

            raw_lines = _extract_page_lines(page)
            page_lines = [
                ln for ln in raw_lines if not _bbox_inside_any(ln["bbox"], table_bboxes)
            ]

            i = 0
            while i < len(page_lines):
                ln = page_lines[i]
                page_text_found = True

                # 1. Monospace / ASCII diagram or code block
                if _is_diagram_line(ln["text"], ln["is_mono"]) or ln["is_mono"]:
                    group = [ln]
                    j = i + 1
                    while j < len(page_lines) and (
                        page_lines[j]["is_mono"]
                        or _is_diagram_line(page_lines[j]["text"], page_lines[j]["is_mono"])
                    ):
                        group.append(page_lines[j])
                        j += 1

                    raw_block = "\n".join(g["text"] for g in group)
                    cleaned_block = clean_extracted_text(raw_block, preserve_line_breaks=True)
                    is_diag = any(_is_diagram_line(g["text"], g["is_mono"]) for g in group)

                    if cleaned_block:
                        if is_diag:
                            fig_content: dict[str, Any] = {
                                "text": cleaned_block,
                                "is_ascii_diagram": True,
                                "exclude_from_embed": True,
                            }
                            if vision_enabled():
                                desc = describe_ascii_diagram(cleaned_block)
                                if desc:
                                    fig_content["description"] = desc
                            items.append(
                                ExtractedItem(
                                    content_type="figure",
                                    content=fig_content,
                                    page_number=page_number,
                                    source={
                                        "parser": "pymupdf",
                                        "layout": "ascii_diagram",
                                        "bounding_box": group[0]["bbox"],
                                    },
                                )
                            )
                        else:
                            items.append(
                                ExtractedItem(
                                    content_type="code",
                                    content={"text": cleaned_block},
                                    page_number=page_number,
                                    source={
                                        "parser": "pymupdf",
                                        "layout": "code_block",
                                        "bounding_box": group[0]["bbox"],
                                    },
                                )
                            )
                    i = j
                    continue

                # 1b. Borderless multi-column table detection
                if _is_multi_column_line(i, page_lines):
                    group = [ln]
                    j = i + 1
                    while j < len(page_lines) and (
                        _is_multi_column_line(j, page_lines)
                        or (
                            page_lines[j].get("bbox")
                            and group[-1].get("bbox")
                            and abs(float(page_lines[j]["bbox"][1]) - float(group[-1]["bbox"][1])) <= 35.0
                            and abs(page_lines[j]["size"] - group[0]["size"]) <= 0.5
                            and not _QA_HEADING_RE.match(page_lines[j]["stripped"])
                            and not _KNOWN_L2_LABEL_RE.match(page_lines[j]["stripped"])
                        )
                    ):
                        group.append(page_lines[j])
                        j += 1
                    table_rows = _extract_borderless_table_rows(group)
                    if len(table_rows) >= 2:
                        items.append(
                            ExtractedItem(
                                content_type="table",
                                content={
                                    "headers": table_rows[0],
                                    "rows": table_rows[1:],
                                    "row_count": len(table_rows),
                                    "column_count": max(map(len, table_rows), default=0),
                                },
                                page_number=page_number,
                                source={
                                    "parser": "pymupdf",
                                    "layout": "borderless_table",
                                    "bounding_box": group[0]["bbox"],
                                },
                            )
                        )
                        i = j
                        continue

                # 2. Check heading (merge consecutive lines of same elevated font size)
                if ln["size"] >= body_size * 1.12 or _QA_HEADING_RE.match(ln["stripped"]) or _MODULE_HEADING_RE.match(ln["stripped"]) or _KNOWN_L2_LABEL_RE.match(ln["stripped"]):
                    group = [ln]
                    j = i + 1
                    while (
                        j < len(page_lines)
                        and page_lines[j]["block_idx"] == ln["block_idx"]
                        and abs(page_lines[j]["size"] - ln["size"]) <= 0.5
                        and not page_lines[j]["is_mono"]
                        and not _KNOWN_L2_LABEL_RE.match(page_lines[j]["stripped"])
                        and not _QA_HEADING_RE.match(page_lines[j]["stripped"])
                    ):
                        group.append(page_lines[j])
                        j += 1

                    merged_text = clean_extracted_text(" ".join(g["stripped"] for g in group))
                    level = _classify_heading_level(
                        merged_text, ln["size"], ln["is_bold"], body_size
                    )
                    if level is not None and merged_text:
                        items.append(
                            ExtractedItem(
                                content_type="heading",
                                content={"text": merged_text, "heading_level": level},
                                page_number=page_number,
                                source={
                                    "parser": "pymupdf",
                                    "heading_level": level,
                                    "font_size": ln["size"],
                                    "bounding_box": ln["bbox"],
                                },
                            )
                        )
                        i = j
                        continue

                # 3. List item (numbered/lettered/bulleted line + its wrapped continuation lines)
                if _LIST_ITEM_RE.match(ln["stripped"]):
                    group = [ln]
                    j = i + 1
                    while (
                        j < len(page_lines)
                        and page_lines[j]["block_idx"] == ln["block_idx"]
                        and not page_lines[j]["is_mono"]
                        and not _LIST_ITEM_RE.match(page_lines[j]["stripped"])
                        and _classify_heading_level(
                            page_lines[j]["stripped"],
                            page_lines[j]["size"],
                            page_lines[j]["is_bold"],
                            body_size,
                        ) is None
                    ):
                        group.append(page_lines[j])
                        j += 1
                    item_text = clean_extracted_text("\n".join(g["stripped"] for g in group))
                    if item_text:
                        items.append(
                            ExtractedItem(
                                content_type="list_item",
                                content={"text": item_text},
                                page_number=page_number,
                                source={
                                    "parser": "pymupdf",
                                    "layout": "list_item",
                                    "bounding_box": ln["bbox"],
                                },
                            )
                        )
                    i = j
                    continue

                # 4. Regular paragraph (group contiguous prose lines in same block)
                group = [ln]
                j = i + 1
                while (
                    j < len(page_lines)
                    and page_lines[j]["block_idx"] == ln["block_idx"]
                    and not page_lines[j]["is_mono"]
                    and not _is_diagram_line(page_lines[j]["text"], page_lines[j]["is_mono"])
                    and not _LIST_ITEM_RE.match(page_lines[j]["stripped"])
                    and _classify_heading_level(
                        page_lines[j]["stripped"],
                        page_lines[j]["size"],
                        page_lines[j]["is_bold"],
                        body_size,
                    ) is None
                ):
                    group.append(page_lines[j])
                    j += 1

                para_text = clean_extracted_text("\n".join(g["stripped"] for g in group))
                if para_text:
                    items.append(
                        ExtractedItem(
                            content_type="paragraph",
                            content={"text": para_text},
                            page_number=page_number,
                            source={
                                "parser": "pymupdf",
                                "bounding_box": ln["bbox"],
                                "coordinate_space": "pdf_points",
                                "layout": "text_block",
                            },
                        )
                    )
                i = j

            # Emit detected tables
            for table_index, table in enumerate(tables, start=1):
                rows = table.extract()
                if not rows:
                    continue
                cleaned_rows = [
                    [clean_extracted_text(str(cell or "")) for cell in row]
                    for row in rows
                ]
                items.append(
                    ExtractedItem(
                        content_type="table",
                        content={
                            "headers": cleaned_rows[0],
                            "rows": cleaned_rows[1:],
                            "row_count": len(cleaned_rows),
                            "column_count": max(map(len, cleaned_rows), default=0),
                        },
                        page_number=page_number,
                        source={
                            "parser": "pymupdf",
                            "table_index": table_index,
                            "bounding_box": getattr(table, "bbox", None),
                        },
                    )
                )

            # OCR fallback for scanned pages
            page_images = page.get_images(full=True)
            if not page_text_found and page_images:
                pixmap = page.get_pixmap(dpi=150, alpha=False)
                for recognized in recognize_page(pixmap.tobytes("png")):
                    ocr_clean = clean_extracted_text(recognized.get("text", ""))
                    if not ocr_clean:
                        continue
                    items.append(
                        ExtractedItem(
                            content_type="ocr_text",
                            content={"text": ocr_clean},
                            page_number=page_number,
                            source={
                                "parser": "paddleocr",
                                "confidence": recognized["confidence"],
                                "bounding_box": recognized["bounding_box"],
                                "coordinate_space": "rendered_image_pixels",
                                "render_dpi": 150,
                            },
                        )
                    )

            # Embedded images -> Gemini Vision description
            for image_index, image_info in enumerate(page_images, start=1):
                xref = image_info[0]
                rects = page.get_image_rects(xref)
                width, height = image_info[2], image_info[3]
                image_source: dict[str, Any] = {
                    "parser": "pymupdf",
                    "reference": f"pdf-image-{xref}",
                    "image_index": image_index,
                    "bounding_boxes": [list(rect) for rect in rects],
                    "coordinate_space": "pdf_points",
                }
                content: dict[str, Any] = {"reference": image_source["reference"]}
                if (
                    vision_enabled()
                    and should_describe_image(width, height, described_images)
                ):
                    described_images += 1
                    embedded = document.extract_image(xref)
                    try:
                        description = describe_image(
                            embedded.get("image", b""),
                            f"image/{embedded.get('ext', 'png')}",
                        )
                    except ProcessingError:
                        description = None
                    if description:
                        content["description"] = description
                items.append(
                    ExtractedItem(
                        content_type="image_reference",
                        content=content,
                        page_number=page_number,
                        source=image_source,
                    )
                )
    except ProcessingError:
        raise
    except Exception as error:
        raise ProcessingError("The PDF could not be fully processed.") from error
    finally:
        document.close()
    return items
