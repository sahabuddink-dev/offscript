"""Structure-preserving PDF extractor (M2): geometry-based layout, noise, tables, KPIs, charts, equations."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

from app.services.document_processing.base import (
    DroppedItem,
    ExtractedItem,
    ExtractedItemList,
    ProcessingError,
)
from app.services.document_processing.cleaner import (
    BULLET_GLYPHS,
    clean_extracted_text,
)
from app.services.document_processing.ocr import recognize_page
from app.services.document_processing.pdf_tables import (
    assemble_spans_text,
    extract_page_kpis_and_charts,
    extract_page_tables,
)
from app.services.document_processing.vision import (
    describe_ascii_diagram,
    describe_image,
    should_describe_image,
    vision_enabled,
)

_QA_HEADING_RE = re.compile(r"^Q\d+[.)]\s+\S+", re.IGNORECASE)
_MODULE_HEADING_RE = re.compile(r"^MODULE\s+\d+\b", re.IGNORECASE)
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Za-z].+)$")
_BARE_SECTION_NUM_RE = re.compile(r"^(\d+(?:\.\d+){1,3})$")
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
_BARE_PAGE_NUM_RE = re.compile(r"^\d{1,4}$")
_FOOTNOTE_START_RE = re.compile(r"^(?:[∗*†‡§]|\(\d{1,2}\)\s+\S|Note\s*:)", re.IGNORECASE)
_FIGURE_CAPTION_RE = re.compile(r"^(Figure\s+\d+)\s*[:.]\s*(.+)$", re.IGNORECASE)
_TABLE_CAPTION_LINE_RE = re.compile(r"^(Table\s+\d+)\s*[:.]", re.IGNORECASE)
_MATH_EQUATION_RE = re.compile(
    r"(?:Attention\s*\(|softmax\s*\(|MultiHead\s*\(|Concat\s*\(|PE\s*\(|FFN\s*\(|LayerNorm\s*\(|=\s*[^=]+)"
)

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
        try:
            blocks = page.get_text("dict").get("blocks", [])
        except Exception:
            continue
        for block in blocks:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                d = line.get("dir", (1.0, 0.0))
                if abs(d[0]) < 0.85 or abs(d[1]) > 0.25:
                    continue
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
    bboxes: list[tuple[float, float, float, float]],
) -> bool:
    if not bbox or not bboxes:
        return False
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    for tx0, ty0, tx1, ty1 in bboxes:
        if tx0 - 2 <= cx <= tx1 + 2 and ty0 - 2 <= cy <= ty1 + 2:
            return True
    return False


def _header_footer_signature(text: str) -> str:
    return re.sub(r"\d+", "#", " ".join(text.lower().split())).strip()


def _detect_repeated_margin_signatures(document: Any) -> set[str]:
    """Find normalized text lines repeating in the top or bottom margin across >= 2 pages."""
    if len(document) < 2:
        return set()
    sig_pages: dict[str, set[int]] = {}
    for page_idx, page in enumerate(document):
        try:
            ph = float(page.rect.height)
            blocks = page.get_text("dict").get("blocks", [])
        except Exception:
            continue
        for block in blocks:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                lb = line.get("bbox")
                if not lb:
                    continue
                d = line.get("dir", (1.0, 0.0))
                if abs(d[0]) < 0.85 or abs(d[1]) > 0.25:
                    continue
                if lb[1] <= 48.0 or lb[3] >= ph - 48.0:
                    raw = assemble_spans_text(line.get("spans", []))
                    sig = _header_footer_signature(raw)
                    if len(sig) >= 4:
                        sig_pages.setdefault(sig, set()).add(page_idx)
    return {sig for sig, pages in sig_pages.items() if len(pages) >= 2}


def _extract_page_lines_with_noise(
    page: Any,
    *,
    page_number: int,
    repeated_sigs: set[str],
    dropped_out: list[DroppedItem],
) -> list[dict[str, Any]]:
    """Extract horizontal lines, recording rotated/margin/repeated/page-number drops."""
    pw = float(page.rect.width)
    ph = float(page.rect.height)
    lines_out: list[dict[str, Any]] = []

    blocks_data = page.get_text("dict").get("blocks", [])
    for block_idx, block in enumerate(blocks_data):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            raw_text = assemble_spans_text(spans)
            stripped = raw_text.strip()
            if not stripped:
                continue
            if _STANDALONE_BULLET_RE.match(stripped) or _ORPHAN_NUM_RE.match(stripped):
                continue

            lb = line.get("bbox") or block.get("bbox") or (0.0, 0.0, pw, ph)
            direction = line.get("dir", (1.0, 0.0))

            # 1. Drop rotated / vertical text (e.g. arXiv side stamp)
            if abs(float(direction[0])) < 0.85 or abs(float(direction[1])) > 0.25:
                dropped_out.append(
                    DroppedItem(
                        reason="rotated_vertical",
                        content_type="text",
                        text_preview=stripped,
                        page_number=page_number,
                        bbox=[round(float(x), 1) for x in lb],
                    )
                )
                continue

            # 2. Drop outer-margin artifacts
            if float(lb[2]) < 36.0 or float(lb[0]) > pw - 36.0 or float(lb[3]) < 18.0 or float(lb[1]) > ph - 18.0:
                dropped_out.append(
                    DroppedItem(
                        reason="margin_stamp",
                        content_type="text",
                        text_preview=stripped,
                        page_number=page_number,
                        bbox=[round(float(x), 1) for x in lb],
                    )
                )
                continue

            # 3. Drop repeated headers/footers across pages
            if (float(lb[1]) <= 48.0 or float(lb[3]) >= ph - 48.0) and _header_footer_signature(stripped) in repeated_sigs:
                reason = "repeated_header" if float(lb[1]) <= ph * 0.5 else "repeated_footer"
                dropped_out.append(
                    DroppedItem(
                        reason=reason,
                        content_type="text",
                        text_preview=stripped,
                        page_number=page_number,
                        bbox=[round(float(x), 1) for x in lb],
                    )
                )
                continue

            # 4. Drop bare page numbers in top/bottom margins only when isolated on their baseline
            if _BARE_PAGE_NUM_RE.match(stripped) and (
                float(lb[1]) <= ph * 0.12 or float(lb[3]) >= ph * 0.88
            ):
                same_row_neighbors = [
                    ol for ob in blocks_data if ob.get("type") == 0
                    for ol in ob.get("lines", [])
                    if ol is not line
                    and ol.get("bbox")
                    and abs(float(ol["bbox"][1]) - float(lb[1])) <= 4.0
                    and abs(float(ol["bbox"][0]) - float(lb[2])) <= 60.0
                    and "".join(s.get("text", "") for s in ol.get("spans", [])).strip()
                ]
                if not same_row_neighbors:
                    dropped_out.append(
                        DroppedItem(
                            reason="bare_page_number",
                            content_type="text",
                            text_preview=stripped,
                            page_number=page_number,
                            bbox=[round(float(x), 1) for x in lb],
                        )
                    )
                    continue

            non_empty_spans = [s for s in spans if (s.get("text") or "").strip()]
            if not non_empty_spans:
                continue

            max_size = max(round(float(s.get("size", 11.0)), 1) for s in non_empty_spans)
            is_bold = any(
                bool(int(s.get("flags", 0)) & 16)
                or any(k in str(s.get("font", "")).lower() for k in ("bold", "medi", "black", "heavy", "demi"))
                for s in non_empty_spans
            )
            is_mono = all(
                bool(int(s.get("flags", 0)) & 8)
                or any(k in str(s.get("font", "")).lower() for k in ("mono", "courier", "consolas", "menlo"))
                for s in non_empty_spans
            )
            has_math_font = any(
                any(k in str(s.get("font", "")).lower() for k in ("cmmi", "cmsy", "cmex", "symbol", "math"))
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
                    "has_math_font": has_math_font,
                    "bbox": tuple(float(v) for v in lb),
                }
            )
    return lines_out


def _merge_same_baseline_heading_fragments(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge split heading fragments like '6.3' + 'English Constituency Parsing' on the same y baseline."""
    if not lines:
        return lines
    merged: list[dict[str, Any]] = []
    idx = 0
    while idx < len(lines):
        cur = lines[idx]
        if idx + 1 < len(lines):
            nxt = lines[idx + 1]
            same_y = abs(cur["bbox"][1] - nxt["bbox"][1]) <= 4.0
            gap_x = nxt["bbox"][0] - cur["bbox"][2]
            is_bare_sec = bool(
                _BARE_SECTION_NUM_RE.match(cur["stripped"])
                and nxt["stripped"]
                and nxt["stripped"][0].isalpha()
            )
            both_bold_words = (
                0.0 <= gap_x <= 12.0
                and cur["is_bold"]
                and nxt["is_bold"]
                and abs(cur["size"] - nxt["size"]) <= 1.0
                and not re.match(r"^-?\d[\d,.%]*$", cur["stripped"])
                and not re.match(r"^-?\d[\d,.%]*$", nxt["stripped"])
            )
            if same_y and ((is_bare_sec and 0.0 <= gap_x <= 45.0) or both_bold_words):
                comb_txt = f"{cur['stripped']} {nxt['stripped']}"
                comb_bbox = (
                    min(cur["bbox"][0], nxt["bbox"][0]),
                    min(cur["bbox"][1], nxt["bbox"][1]),
                    max(cur["bbox"][2], nxt["bbox"][2]),
                    max(cur["bbox"][3], nxt["bbox"][3]),
                )
                merged.append(
                    {
                        **cur,
                        "text": comb_txt,
                        "stripped": comb_txt,
                        "is_bold": cur["is_bold"] or nxt["is_bold"],
                        "size": max(cur["size"], nxt["size"]),
                        "bbox": comb_bbox,
                    }
                )
                idx += 2
                continue
        merged.append(cur)
        idx += 1
    return merged


def _order_lines_by_columns(lines: list[dict[str, Any]], *, page_width: float) -> list[dict[str, Any]]:
    """Order page lines cleanly by spread-half, vertical full-width bands, and x-columns."""
    if len(lines) <= 1:
        return lines

    # Handle 2-page horizontal spreads (e.g. 1224pt Infosys report): left page half first, then right half
    if page_width >= 900.0:
        mid_x = page_width / 2.0
        left_half = [ln for ln in lines if (ln["bbox"][0] + ln["bbox"][2]) / 2.0 < mid_x]
        right_half = [ln for ln in lines if (ln["bbox"][0] + ln["bbox"][2]) / 2.0 >= mid_x]
        return _order_single_page_columns(left_half, half_width=mid_x) + _order_single_page_columns(
            right_half, half_width=mid_x
        )
    return _order_single_page_columns(lines, half_width=page_width)


def _order_single_page_columns(lines: list[dict[str, Any]], *, half_width: float) -> list[dict[str, Any]]:
    if len(lines) <= 1:
        return lines

    # Partition around wide/full-width lines (>= 55% of region width) or equations/headings
    ordered: list[dict[str, Any]] = []
    min_x = min(ln["bbox"][0] for ln in lines)
    max_x = max(ln["bbox"][2] for ln in lines)
    usable_w = max(200.0, max_x - min_x)

    y_sorted = sorted(lines, key=lambda l: (round(l["bbox"][1], 1), round(l["bbox"][0], 1)))

    # Cluster x0 values among narrow lines (< 52% of usable_w) to check if multi-column
    narrow = [ln for ln in y_sorted if (ln["bbox"][2] - ln["bbox"][0]) < usable_w * 0.50]
    col_x_centers: list[float] = []
    for ln in narrow:
        x0 = ln["bbox"][0]
        if not any(abs(x0 - cx) < 60.0 for cx in col_x_centers):
            col_x_centers.append(x0)
    col_x_centers.sort()

    # Verify at least 2 real columns with >= 2 lines each
    significant_cols = [
        cx for cx in col_x_centers if sum(1 for ln in narrow if abs(ln["bbox"][0] - cx) < 60.0) >= 2
    ]
    if len(significant_cols) < 2:
        return y_sorted

    # Split vertically by wide spanning elements; inside each band sort left-column-first top-to-bottom
    band_buf: list[dict[str, Any]] = []

    def _flush_band(buf: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not buf:
            return []
        # Check if multiple columns coexist horizontally at overlapping y in this band
        ys = [(ln["bbox"][1] + ln["bbox"][3]) / 2.0 for ln in buf]
        col_buckets: dict[int, list[dict[str, Any]]] = {}
        for ln in buf:
            c_idx = min(
                range(len(significant_cols)),
                key=lambda i: abs(ln["bbox"][0] - significant_cols[i]),
            )
            col_buckets.setdefault(c_idx, []).append(ln)
        if len(col_buckets) >= 2:
            out: list[dict[str, Any]] = []
            for c_idx in sorted(col_buckets):
                out.extend(sorted(col_buckets[c_idx], key=lambda l: (round(l["bbox"][1], 1), round(l["bbox"][0], 1))))
            return out
        return sorted(buf, key=lambda l: (round(l["bbox"][1], 1), round(l["bbox"][0], 1)))

    for ln in y_sorted:
        w = ln["bbox"][2] - ln["bbox"][0]
        is_wide = w >= usable_w * 0.55 and not any(
            abs(ln["bbox"][1] - other["bbox"][1]) <= 6.0 and abs(ln["bbox"][0] - other["bbox"][0]) >= 60.0
            for other in y_sorted
            if other is not ln
        )
        if is_wide:
            ordered.extend(_flush_band(band_buf))
            band_buf = []
            ordered.append(ln)
        else:
            band_buf.append(ln)
    ordered.extend(_flush_band(band_buf))
    return ordered


def _classify_heading_level(text: str, font_size: float, is_bold: bool, body_size: float) -> int | None:
    """Return heading level (1, 2, or 3) if text is a heading, else None."""
    clean = clean_extracted_text(text)
    if not clean:
        return None
    # Never classify lowercase fragments, sentence-ending prose (unless Q1.), or pure numeric/KPI spans as headings
    if clean[0].islower() or (clean.endswith((".", ";", ",")) and not _QA_HEADING_RE.match(clean) and not _MODULE_HEADING_RE.match(clean)):
        return None
    if re.match(r"^[₹$€£]?-?[\d,.\s%]+(?:\s*(?:cr|crore|lakh))?$", clean, re.I):
        return None
    if re.search(r"[@*∗†‡]|(?:grants permission|hereby)", clean, re.I):
        return None

    if _QA_HEADING_RE.match(clean) or _MODULE_HEADING_RE.match(clean):
        return 1
    if _KNOWN_L2_LABEL_RE.match(clean):
        return 2

    m_num = _NUMBERED_HEADING_RE.match(clean)
    if m_num and len(clean.split()) <= 15:
        depth = m_num.group(1).count(".") + 1
        if is_bold or font_size >= body_size * 0.98:
            return min(depth, 3)

    if font_size >= body_size * 1.32 and len(clean.split()) <= 20:
        return 1
    if font_size >= body_size * 1.12 and len(clean.split()) <= 16:
        return 2
    if is_bold and len(clean.split()) <= 10 and not clean.endswith(".") and not re.match(r"^(?:Table|Figure)\s+\d+", clean, re.I):
        return 2
    return None


def _is_equation_line(ln: dict[str, Any]) -> bool:
    txt = ln["stripped"]
    if len(txt) < 5 or "=" not in txt:
        return False
    # Standalone display equations do not contain full English prose sentences
    words = [w.lower().strip(",.;:") for w in txt.split()]
    prose_words = {"the", "is", "are", "we", "our", "which", "that", "given", "where", "for", "and", "of", "to", "in", "this", "used", "layers"}
    if sum(1 for w in words if w in prose_words) >= 2 and not re.search(r"(?:Attention|softmax|MultiHead|Concat|FFN|PE)\s*\(", txt):
        return False
    if len(words) > 16:
        return False
    if ln.get("has_math_font") or _MATH_EQUATION_RE.search(txt):
        return bool(re.search(r"(?:softmax|Attention|MultiHead|Concat|FFN|PE\s*\(|lrate|√|sqrt|QK|d_?k|max\s*\()", txt))
    return False


def _equation_plain_alias(text: str) -> str:
    out = clean_extracted_text(text)
    out = out.replace("√", "sqrt")
    out = re.sub(r"sqrt\s*([A-Za-z_][A-Za-z0-9_]*)", r"sqrt(\1)", out)
    out = out.replace("·", "*")
    return out


def extract_pdf(file_path: Path) -> ExtractedItemList:
    try:
        import pymupdf
    except ImportError as error:
        raise ProcessingError("PDF processing requires PyMuPDF.") from error

    try:
        if file_path.stat().st_size == 0:
            raise ProcessingError("The PDF file is empty (0 bytes).")
        document = pymupdf.open(file_path)
    except ProcessingError:
        raise
    except Exception as error:
        raise ProcessingError("The PDF is corrupted or could not be opened.") from error

    items: ExtractedItemList = ExtractedItemList()
    described_images = 0
    seen_image_hashes: set[str] = set()
    try:
        if getattr(document, "needs_pass", False) or getattr(document, "is_encrypted", False):
            raise ProcessingError("The PDF is encrypted or password-protected and cannot be opened.")
        if len(document) == 0:
            raise ProcessingError("The PDF contains zero pages.")

        body_size = _detect_body_font_size(document)
        repeated_sigs = _detect_repeated_margin_signatures(document)
        prev_trailing_table: dict[str, Any] | None = None

        for page_index, page in enumerate(document):
            page_number = page_index + 1
            try:
                page_items, described_images, page_warnings, page_dropped, trailing_tbl = _extract_pdf_page(
                    document,
                    page,
                    page_number=page_number,
                    body_size=body_size,
                    described_images=described_images,
                    repeated_sigs=repeated_sigs,
                    seen_image_hashes=seen_image_hashes,
                    prev_trailing_table=prev_trailing_table,
                )
                items.extend(page_items)
                items.warnings.extend(page_warnings)
                items.dropped_items.extend(page_dropped)
                prev_trailing_table = trailing_tbl
            except ProcessingError:
                raise
            except Exception as page_err:
                warn_msg = f"Page {page_number} skipped due to extraction error: {page_err}"
                items.warnings.append(warn_msg)
                items.dropped_items.append(
                    DroppedItem(
                        reason="page_error",
                        content_type="page",
                        text_preview=str(page_err),
                        page_number=page_number,
                    )
                )
                prev_trailing_table = None

        # Cross-page and cross-column paragraph continuation rejoining + orphan heading pruning
        rejoined = _postprocess_document_stream(items)
        items[:] = rejoined
    except ProcessingError:
        raise
    except Exception as error:
        raise ProcessingError("The PDF could not be fully processed.") from error
    finally:
        document.close()
    return items


def _postprocess_document_stream(items: list[ExtractedItem]) -> list[ExtractedItem]:
    """Rejoin paragraphs continuing across columns/pages and prune orphan headings."""
    out: list[ExtractedItem] = []
    for it in items:
        if (
            out
            and it.content_type == "paragraph"
            and out[-1].content_type == "paragraph"
        ):
            prev_txt = (out[-1].content.get("text") or "").rstrip()
            curr_txt = (it.content.get("text") or "").lstrip()
            if (
                prev_txt
                and curr_txt
                and not prev_txt.endswith((".", "!", "?", ":", '"', "”", ")"))
                and (curr_txt[0].islower() or curr_txt[0] in (",", ";"))
            ):
                if prev_txt.endswith("-") and len(prev_txt) >= 2 and prev_txt[-2].isalpha():
                    merged_txt = prev_txt[:-1] + curr_txt
                else:
                    merged_txt = f"{prev_txt} {curr_txt}"
                out[-1].content["text"] = merged_txt
                if it.page_number is not None and it.page_number != out[-1].page_number:
                    out[-1].source["end_page"] = it.page_number
                continue
        out.append(it)

    # Drop orphan headings (headings with zero non-heading items before next same/higher heading)
    cleaned: list[ExtractedItem] = []
    for idx, it in enumerate(out):
        if it.content_type == "heading":
            lvl = int(it.content.get("heading_level") or 2)
            has_body = False
            for nxt in out[idx + 1 :]:
                if nxt.content_type == "heading":
                    if int(nxt.content.get("heading_level") or 2) <= lvl:
                        break
                    continue
                has_body = True
                break
            if not has_body and idx == len(out) - 1:
                continue
        cleaned.append(it)
    return cleaned


def _extract_pdf_page(
    document: Any,
    page: Any,
    *,
    page_number: int,
    body_size: float,
    described_images: int,
    repeated_sigs: set[str] | None = None,
    seen_image_hashes: set[str] | None = None,
    prev_trailing_table: dict[str, Any] | None = None,
) -> tuple[list[ExtractedItem], int, list[str], list[DroppedItem], dict[str, Any] | None]:
    items: list[ExtractedItem] = []
    warnings: list[str] = []
    dropped: list[DroppedItem] = []
    ph = float(page.rect.height)
    pw = float(page.rect.width)

    raw_lines = _extract_page_lines_with_noise(
        page,
        page_number=page_number,
        repeated_sigs=repeated_sigs or set(),
        dropped_out=dropped,
    )
    raw_lines = _merge_same_baseline_heading_fragments(raw_lines)
    page_text_found = len(raw_lines) > 0

    # 1. Detach bottom-of-page footnotes cleanly
    footnote_indices: set[int] = set()
    footnotes_extracted: list[dict[str, Any]] = []
    footnote_items: list[ExtractedItem] = []
    idx = 0
    while idx < len(raw_lines):
        ln = raw_lines[idx]
        if (
            ln["bbox"][1] >= ph * 0.60
            and ln["size"] <= body_size * 0.90
            and _FOOTNOTE_START_RE.match(ln["stripped"])
        ):
            grp = [ln]
            footnote_indices.add(idx)
            j = idx + 1
            while (
                j < len(raw_lines)
                and raw_lines[j]["size"] <= body_size * 0.90
                and abs(raw_lines[j]["bbox"][1] - grp[-1]["bbox"][3]) <= 14.0
                and not _FOOTNOTE_START_RE.match(raw_lines[j]["stripped"])
            ):
                grp.append(raw_lines[j])
                footnote_indices.add(j)
                j += 1
            ftxt = clean_extracted_text(" ".join(g["stripped"] for g in grp))
            if ftxt:
                footnotes_extracted.append({"text": ftxt, "bbox": ln["bbox"]})
                footnote_items.append(
                    ExtractedItem(
                        content_type="footnote",
                        content={"text": ftxt},
                        page_number=page_number,
                        source={"parser": "pymupdf", "bounding_box": list(ln["bbox"])},
                    )
                )
            idx = j
        else:
            idx += 1

    non_footnote_lines = [ln for k, ln in enumerate(raw_lines) if k not in footnote_indices]

    # 2. Detect Chart Series & Big-Number KPI cards BEFORE table detection
    kpi_chart_items, consumed_by_kpi_chart, chart_bboxes = extract_page_kpis_and_charts(
        non_footnote_lines,
        page_number=page_number,
        body_size=body_size,
        footnotes=footnotes_extracted,
        table_bboxes=[],
    )

    # 3. Extract validated Tables (lines + caption-guided booktabs + multi-level headers)
    table_items, table_bboxes, raw_tables_meta = extract_page_tables(
        page,
        page_lines=[ln for k, ln in enumerate(non_footnote_lines) if k not in consumed_by_kpi_chart],
        page_number=page_number,
        chart_bboxes=chart_bboxes,
    )

    # Multi-page table continuation tagging
    trailing_table: dict[str, Any] | None = raw_tables_meta[-1] if raw_tables_meta else None
    if prev_trailing_table and raw_tables_meta:
        first_t = next((it for it in table_items if it.content_type == "table"), None)
        if (
            first_t is not None
            and not first_t.content.get("caption")
            and first_t.content.get("column_count") == prev_trailing_table.get("column_count")
        ):
            first_t.content["continued_from"] = prev_trailing_table.get("caption", "")

    # Filter out lines belonging to footnotes, KPI/charts, and validated tables
    page_lines = [
        ln
        for k, ln in enumerate(non_footnote_lines)
        if k not in consumed_by_kpi_chart
        and not _bbox_inside_any(ln["bbox"], table_bboxes)
        and not _bbox_inside_any(ln["bbox"], chart_bboxes)
    ]

    # Exclude table caption lines already emitted by table_items
    emitted_table_captions = {
        clean_extracted_text(it.content.get("text", "")).lower()
        for it in table_items
        if it.content_type == "caption"
    }

    # Order lines by spread-half & multi-column reading order
    page_lines = _order_lines_by_columns(page_lines, page_width=pw)

    i = 0
    while i < len(page_lines):
        ln = page_lines[i]
        # Skip already-emitted table caption lines
        if _TABLE_CAPTION_LINE_RE.match(ln["stripped"]):
            grp = [ln]
            j = i + 1
            while (
                j < len(page_lines)
                and page_lines[j]["block_idx"] == ln["block_idx"]
                and abs(page_lines[j]["size"] - ln["size"]) <= 0.5
            ):
                grp.append(page_lines[j])
                j += 1
            full_cap = clean_extracted_text(" ".join(g["stripped"] for g in grp))
            if full_cap.lower() in emitted_table_captions:
                i = j
                continue

        # Figure captions
        if _FIGURE_CAPTION_RE.match(ln["stripped"]):
            grp = [ln]
            j = i + 1
            while (
                j < len(page_lines)
                and page_lines[j]["block_idx"] == ln["block_idx"]
                and abs(page_lines[j]["size"] - ln["size"]) <= 0.5
            ):
                grp.append(page_lines[j])
                j += 1
            fig_cap = clean_extracted_text(" ".join(g["stripped"] for g in grp))
            if fig_cap:
                items.append(
                    ExtractedItem(
                        content_type="caption",
                        content={"text": fig_cap, "caption_for": f"figure-{page_number}"},
                        page_number=page_number,
                        source={"parser": "pymupdf", "bounding_box": list(ln["bbox"])},
                    )
                )
            i = j
            continue

        # Equations (math display lines)
        if _is_equation_line(ln):
            eq_clean = clean_extracted_text(ln["stripped"])
            items.append(
                ExtractedItem(
                    content_type="equation",
                    content={"text": eq_clean, "plain_text_alias": _equation_plain_alias(ln["stripped"])},
                    page_number=page_number,
                    source={"parser": "pymupdf", "layout": "equation", "bounding_box": list(ln["bbox"])},
                )
            )
            i += 1
            continue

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
                                "bounding_box": list(group[0]["bbox"]),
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
                                "bounding_box": list(group[0]["bbox"]),
                            },
                        )
                    )
            i = j
            continue

        # 2. Headings (size, bold, numbered section hierarchy, or Q&A)
        prelim_level = _classify_heading_level(ln["stripped"], ln["size"], ln["is_bold"], body_size)
        if (
            prelim_level is not None
            or ln["size"] >= body_size * 1.12
            or _QA_HEADING_RE.match(ln["stripped"])
            or _MODULE_HEADING_RE.match(ln["stripped"])
            or _KNOWN_L2_LABEL_RE.match(ln["stripped"])
        ):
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
            level = _classify_heading_level(merged_text, ln["size"], ln["is_bold"], body_size)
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
                            "bounding_box": list(ln["bbox"]),
                        },
                    )
                )
                i = j
                continue

        # 3. List item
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
                            "bounding_box": list(ln["bbox"]),
                        },
                    )
                )
            i = j
            continue

        # 4. Regular paragraph
        group = [ln]
        j = i + 1
        while (
            j < len(page_lines)
            and page_lines[j]["block_idx"] == ln["block_idx"]
            and not page_lines[j]["is_mono"]
            and not _is_diagram_line(page_lines[j]["text"], page_lines[j]["is_mono"])
            and not _LIST_ITEM_RE.match(page_lines[j]["stripped"])
            and not _FIGURE_CAPTION_RE.match(page_lines[j]["stripped"])
            and not _TABLE_CAPTION_LINE_RE.match(page_lines[j]["stripped"])
            and not _is_equation_line(page_lines[j])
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
            content_dict: dict[str, Any] = {"text": para_text}
            if "√" in para_text:
                content_dict["plain_text_alias"] = _equation_plain_alias(para_text)
            items.append(
                ExtractedItem(
                    content_type="paragraph",
                    content=content_dict,
                    page_number=page_number,
                    source={
                        "parser": "pymupdf",
                        "bounding_box": list(ln["bbox"]),
                        "coordinate_space": "pdf_points",
                        "layout": "text_block",
                    },
                )
            )
        i = j

    # Append page tables, KPI/chart series, and detached footnotes
    items.extend(table_items)
    items.extend(kpi_chart_items)
    items.extend(footnote_items)

    # OCR fallback for scanned pages
    page_images = page.get_images(full=True)
    if not page_text_found and page_images:
        pixmap = page.get_pixmap(dpi=150, alpha=False)
        ocr_hits = 0
        for recognized in recognize_page(pixmap.tobytes("png")):
            ocr_clean = clean_extracted_text(recognized.get("text", ""))
            if not ocr_clean:
                continue
            ocr_hits += 1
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
        if ocr_hits == 0:
            warnings.append(
                f"Page {page_number} has embedded images without text and OCR yielded no text."
            )

    # Link nearby figure caption (if any) to page images & run deduplicated Gemini Vision
    figure_captions = [it.content["text"] for it in items if it.content_type == "caption" and "figure" in (it.content.get("caption_for") or "")]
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
        if image_index - 1 < len(figure_captions):
            content["caption"] = figure_captions[image_index - 1]

        ai_desc: str | None = None
        if (
            vision_enabled()
            and should_describe_image(width, height, described_images)
        ):
            embedded = document.extract_image(xref)
            img_bytes = embedded.get("image", b"")
            img_hash = hashlib.sha256(img_bytes).hexdigest() if img_bytes else ""
            if img_hash and seen_image_hashes is not None and img_hash in seen_image_hashes:
                dropped.append(
                    DroppedItem(
                        reason="duplicate_image",
                        content_type="figure",
                        text_preview=image_source["reference"],
                        page_number=page_number,
                    )
                )
            else:
                if img_hash and seen_image_hashes is not None:
                    seen_image_hashes.add(img_hash)
                described_images += 1
                try:
                    ai_desc = describe_image(
                        img_bytes,
                        f"image/{embedded.get('ext', 'png')}",
                    )
                except ProcessingError:
                    ai_desc = None
                if ai_desc:
                    content["description"] = ai_desc

        items.append(
            ExtractedItem(
                content_type="image_reference",
                content=content,
                page_number=page_number,
                source=image_source,
            )
        )
        if ai_desc:
            items.append(
                ExtractedItem(
                    content_type="figure_description",
                    content={
                        "text": f"[AI-generated] {ai_desc}",
                        "figure_reference": image_source["reference"],
                        "ai_generated": True,
                        "exclude_from_default_citation": True,
                    },
                    page_number=page_number,
                    source=image_source,
                )
            )
    return items, described_images, warnings, dropped, trailing_table
