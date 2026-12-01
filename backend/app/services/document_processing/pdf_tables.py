"""Geometry-based PDF table, KPI, chart series, and equation extractors (M2)."""
from __future__ import annotations

import re
from typing import Any

from app.services.document_processing.base import ExtractedItem
from app.services.document_processing.cleaner import (
    clean_extracted_text,
    normalize_span_text,
)

_TABLE_CAPTION_RE = re.compile(r"^(Table\s+\d+)\s*[:.]\s*(.*)$", re.IGNORECASE)
_YEAR_TICK_RE = re.compile(r"^(?:19|20)\d{2}$|^FY\s*\d{2,4}$", re.IGNORECASE)
_NUMERIC_TOKEN_RE = re.compile(
    r"^(?:[₹$€£]?\s*-?\d[\d,]*(?:\.\d+)?%?(?:\s*(?:cr|crore|lakh|mn|bn|m|k|days?|hrs?))?|"
    r"[A-Z]{2,4}\s+rating)$",
    re.IGNORECASE,
)
_KPI_UNIT_RE = re.compile(r"^(?:in\s+[₹$€£%]|₹|%|in\s+crore|in\s+lakh)", re.IGNORECASE)


def assemble_spans_text(spans: list[dict[str, Any]], *, preserve_math: bool = True) -> str:
    """Assemble PyMuPDF line spans cleanly, normalizing Rupee glyphs and sub/superscripts."""
    non_empty = [s for s in spans if (s.get("text") or "").strip()]
    if not non_empty:
        return ""

    # Determine dominant baseline y0 and font size
    normal_candidates = [s for s in non_empty if len((s.get("text") or "").strip()) >= 2] or non_empty
    base_size = max(float(s.get("size", 10.0)) for s in normal_candidates)
    base_y0 = max(float((s.get("bbox") or [0, 0, 0, 0])[1]) for s in normal_candidates)

    parts: list[str] = []
    for idx, sp in enumerate(spans):
        raw = normalize_span_text(sp.get("text", ""), sp.get("font", ""))
        if not raw:
            continue
        stripped = raw.strip()
        if not stripped:
            if parts and not parts[-1].endswith(" "):
                parts.append(" ")
            continue

        sz = float(sp.get("size", base_size))
        y0 = float((sp.get("bbox") or [0, base_y0, 0, 0])[1])
        flags = int(sp.get("flags", 0))
        prev_joined = "".join(parts)

        is_small = sz <= base_size * 0.78
        is_sup = preserve_math and (bool(flags & 1) or (is_small and y0 < base_y0 - 0.8))
        is_sub = preserve_math and (not is_sup and is_small and y0 > base_y0 + 1.0)

        if is_sup and len(stripped) <= 6 and re.match(r"^[A-Za-z0-9+\-]+$", stripped):
            # Only format mathematical exponents (10^18, QK^T) cleanly
            if re.search(r"(?:10|QK|x|e|\d)$", prev_joined.rstrip(), re.IGNORECASE):
                parts.append(f"^{stripped}")
                continue
        if is_sub and len(stripped) <= 6 and re.match(r"^[A-Za-z0-9,]+$", stripped):
            if re.search(r"[A-Za-z_]$", prev_joined.rstrip()):
                parts.append(f"_{stripped}")
                continue

        parts.append(raw)

    joined = "".join(parts)
    # Normalize "9.6 · 10^18" -> "9.6 x 10^18"
    joined = re.sub(r"(\d(?:\.\d+)?)\s*[·⋅]\s*(10\^\d+)", r"\1 x \2", joined)
    return joined


def _caption_short(caption_text: str) -> str:
    m = _TABLE_CAPTION_RE.match(caption_text.strip())
    if not m:
        return caption_text[:80]
    label = m.group(1)
    body = clean_extracted_text(m.group(2))
    short = " ".join(body.split()[:10])
    return f"{label}: {short}" if short else label


def build_linearised_table_row(
    headers: list[str],
    row: list[str],
    *,
    caption: str = "",
) -> str:
    """Linearise one table row with caption & hierarchical column header context."""
    pairs: list[str] = []
    for idx, val in enumerate(row):
        clean_v = clean_extracted_text(str(val or ""))
        if not clean_v:
            continue
        col_name = clean_extracted_text(headers[idx]) if idx < len(headers) and headers[idx] else f"Col{idx + 1}"
        pairs.append(f"{col_name}: {clean_v}")
    prefix = _caption_short(caption) if caption else "Table"
    return f"{prefix} | " + " | ".join(pairs) if pairs else ""


def should_reject_table(
    rows: list[list[str]],
    *,
    has_adjacent_caption: bool = False,
) -> bool:
    """Reject prose paragraphs, bullet lists, equations, or empty grids falsely flagged as tables."""
    if not rows or len(rows) < 2:
        return True
    col_count = max((len(r) for r in rows), default=0)
    if col_count < 2:
        return True

    non_empty_cells = [c.strip() for r in rows for c in r if c and c.strip()]
    total_cells = sum(len(r) for r in rows)
    if not non_empty_cells:
        return True

    # Empty grid scatter (e.g. attention weight plots)
    if len(non_empty_cells) / max(1, total_cells) < 0.35:
        return True

    # Check single-column collapse (only one column actually holds text across rows)
    populated_cols = {
        c_idx
        for r in rows
        for c_idx, cell in enumerate(r)
        if cell and cell.strip()
    }
    if len(populated_cols) < 2:
        return True

    # Check prose / long sentences mis-sliced into cells
    avg_words = sum(len(c.split()) for c in non_empty_cells) / len(non_empty_cells)
    if avg_words > 10.0:
        return True

    sentence_cells = sum(
        1 for c in non_empty_cells if len(c.split()) >= 4 and c.endswith((".", "?", "!"))
    )
    if sentence_cells / len(non_empty_cells) >= 0.35 and not has_adjacent_caption:
        return True

    # Reject fragmented broken-word cells (PyMuPDF text-strategy slicing e.g. 'output value', 's. These')
    tiny_frag_headers = sum(1 for c in (rows[0] or []) if c.strip() and len(c.strip()) <= 3 and not re.search(r"\d", c))
    if tiny_frag_headers >= max(2, col_count // 2) and not has_adjacent_caption:
        return True

    # Without an explicit "Table N" caption, require some structured tabular signal (numeric ratio >= 12% or >= 3 rows)
    numeric_cells = sum(1 for c in non_empty_cells if re.search(r"\d", c))
    numeric_ratio = numeric_cells / len(non_empty_cells)
    if not has_adjacent_caption and numeric_ratio < 0.12 and len(rows) < 4:
        return True

    return False


def _assemble_rect_text(spans_in_rect: list[dict[str, Any]]) -> str:
    """Re-assemble lines sorted top-to-bottom, left-to-right within a cell bbox."""
    if not spans_in_rect:
        return ""
    lines_by_y: list[list[dict[str, Any]]] = []
    for sp in sorted(spans_in_rect, key=lambda s: (round(s["bbox"][1], 1), round(s["bbox"][0], 1))):
        y0 = float(sp["bbox"][1])
        if not lines_by_y or abs(y0 - float(lines_by_y[-1][0]["bbox"][1])) > 5.0:
            lines_by_y.append([sp])
        else:
            lines_by_y[-1].append(sp)
    assembled_lines = [
        clean_extracted_text(assemble_spans_text(sorted(line_sp, key=lambda s: s["bbox"][0])))
        for line_sp in lines_by_y
    ]
    return " ".join(ln for ln in assembled_lines if ln).strip()


def _extract_booktabs_table_from_region(
    lines_in_region: list[dict[str, Any]],
    hlines: list[float],
    *,
    caption: str,
) -> dict[str, Any] | None:
    """Parse a horizontal-rule delimited scientific table with optional 2-level headers."""
    if len(lines_in_region) < 3:
        return None

    # Determine header-to-data boundary y (midrule after column names, typically hlines[1] or [2])
    min_y = min(float(l["bbox"][1]) for l in lines_in_region)
    max_y = max(float(l["bbox"][3]) for l in lines_in_region)
    interior_rules = [y for y in hlines if min_y + 8.0 < y < min_y + 42.0]
    header_bottom_y = max(interior_rules) if interior_rules else (min_y + 24.0)

    header_lines = [
        l for l in lines_in_region
        if (float(l["bbox"][1]) + float(l["bbox"][3])) / 2.0 < header_bottom_y
    ]
    data_lines = [
        l for l in lines_in_region
        if (float(l["bbox"][1]) + float(l["bbox"][3])) / 2.0 >= header_bottom_y
    ]
    if not header_lines or not data_lines:
        return None

    # Group header lines into y-bands
    header_lines_sorted = sorted(header_lines, key=lambda l: (round(l["bbox"][1], 1), round(l["bbox"][0], 1)))
    h_bands: list[list[dict[str, Any]]] = []
    for hl in header_lines_sorted:
        if not h_bands or abs(float(hl["bbox"][1]) - float(h_bands[-1][0]["bbox"][1])) > 5.0:
            h_bands.append([hl])
        else:
            h_bands[-1].append(hl)

    # Resolve leaf columns cleanly across multi-line & 2-level super-headers:
    # - upper header spanning >=2 lower labels -> super-header
    # - upper header spanning 1 lower label -> merged single-column header ("Sequential Operations")
    # - upper header with 0 lower labels -> standalone column ("Layer Type", "Model")
    col_slots: list[dict[str, Any]] = []
    if len(h_bands) == 1:
        for li in sorted(h_bands[0], key=lambda l: float(l["bbox"][0])):
            x0, _, x1, _ = [float(v) for v in li["bbox"]]
            col_slots.append(
                {
                    "x0": x0,
                    "x1": x1,
                    "mid": (x0 + x1) / 2.0,
                    "leaf_label": clean_extracted_text(li["stripped"]),
                    "super_label": None,
                }
            )
    else:
        bottom_items = sorted(h_bands[-1], key=lambda l: float(l["bbox"][0]))
        consumed_bottom: set[int] = set()
        super_groups: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        for upper_band in h_bands[:-1]:
            for u in upper_band:
                ux0, _, ux1, _ = [float(v) for v in u["bbox"]]
                children: list[tuple[int, dict[str, Any]]] = [
                    (b_i, b_it)
                    for b_i, b_it in enumerate(bottom_items)
                    if b_i not in consumed_bottom
                    and (float(b_it["bbox"][0]) + float(b_it["bbox"][2])) / 2.0 >= ux0 - 14.0
                    and (float(b_it["bbox"][0]) + float(b_it["bbox"][2])) / 2.0 <= ux1 + 14.0
                ]
                if len(children) >= 2:
                    for b_i, _ in children:
                        consumed_bottom.add(b_i)
                    super_groups.append((u, [b_it for _, b_it in children]))
                elif len(children) == 1:
                    b_i, b_it = children[0]
                    consumed_bottom.add(b_i)
                    x0 = min(ux0, float(b_it["bbox"][0]))
                    x1 = max(ux1, float(b_it["bbox"][2]))
                    merged_lbl = f"{clean_extracted_text(u['stripped'])} {clean_extracted_text(b_it['stripped'])}"
                    col_slots.append(
                        {"x0": x0, "x1": x1, "mid": (x0 + x1) / 2.0, "leaf_label": merged_lbl, "super_label": None}
                    )
                else:
                    col_slots.append(
                        {
                            "x0": ux0,
                            "x1": ux1,
                            "mid": (ux0 + ux1) / 2.0,
                            "leaf_label": clean_extracted_text(u["stripped"]),
                            "super_label": None,
                        }
                    )
        for u, chs in super_groups:
            utxt = clean_extracted_text(u["stripped"])
            for ch in chs:
                x0, _, x1, _ = [float(v) for v in ch["bbox"]]
                col_slots.append(
                    {
                        "x0": x0,
                        "x1": x1,
                        "mid": (x0 + x1) / 2.0,
                        "leaf_label": clean_extracted_text(ch["stripped"]),
                        "super_label": utxt,
                    }
                )
        for b_i, b_it in enumerate(bottom_items):
            if b_i not in consumed_bottom:
                x0, _, x1, _ = [float(v) for v in b_it["bbox"]]
                col_slots.append(
                    {
                        "x0": x0,
                        "x1": x1,
                        "mid": (x0 + x1) / 2.0,
                        "leaf_label": clean_extracted_text(b_it["stripped"]),
                        "super_label": None,
                    }
                )
        col_slots.sort(key=lambda cs: cs["x0"])

    if len(col_slots) < 2:
        return None
    for idx, cs in enumerate(col_slots):
        cs["index"] = idx

    headers: list[str] = []
    hierarchy: list[str] = []
    for cs in col_slots:
        if cs["super_label"]:
            headers.append(f"{cs['super_label']} {cs['leaf_label']}")
            hierarchy.append(f"{cs['super_label']} > {cs['leaf_label']}")
        else:
            headers.append(cs["leaf_label"])
            hierarchy.append(cs["leaf_label"])

    # Cluster data_lines into horizontal rows (dy <= 5.0pt)
    data_sorted = sorted(data_lines, key=lambda l: (round(l["bbox"][1], 1), round(l["bbox"][0], 1)))
    data_bands: list[list[dict[str, Any]]] = []
    for dl in data_sorted:
        if not data_bands or abs(float(dl["bbox"][1]) - float(data_bands[-1][0]["bbox"][1])) > 5.0:
            data_bands.append([dl])
        else:
            data_bands[-1].append(dl)

    rows: list[list[str]] = []
    for band in data_bands:
        row_cells = [""] * len(col_slots)
        band_sorted = sorted(band, key=lambda l: float(l["bbox"][0]))
        for cell_ln in band_sorted:
            cx0, _, cx1, _ = [float(v) for v in cell_ln["bbox"]]
            cmid = (cx0 + cx1) / 2.0
            txt = clean_extracted_text(cell_ln["stripped"])
            if not txt:
                continue

            # Find columns that overlap or nearest column center
            # Check if a value is centered across sibling sub-columns sharing the same super_label
            # (e.g. Transformer base "3.3 x 10^18" centered between EN-DE and EN-FR under Training Cost)
            matching_col = min(col_slots, key=lambda cs: abs(cs["mid"] - cmid))
            super_lbl = matching_col["super_label"]
            if super_lbl:
                siblings = [cs for cs in col_slots if cs["super_label"] == super_lbl]
                if len(siblings) >= 2:
                    sibling_occupied = any(
                        sib is not matching_col
                        and any(
                            sib["x0"] - 10 <= (float(other["bbox"][0]) + float(other["bbox"][2])) / 2.0 <= sib["x1"] + 10
                            for other in band_sorted
                            if other is not cell_ln
                        )
                        for sib in siblings
                    )
                    if not sibling_occupied:
                        # Centered single shared value across sibling sub-columns -> populate all siblings
                        s_left = min(s["mid"] for s in siblings)
                        s_right = max(s["mid"] for s in siblings)
                        if s_left <= cmid <= s_right and abs(cmid - (s_left + s_right) / 2.0) <= 18.0:
                            for sib in siblings:
                                idx = sib["index"]
                                row_cells[idx] = f"{row_cells[idx]} {txt}".strip() if row_cells[idx] else txt
                            continue

            idx = matching_col["index"]
            row_cells[idx] = f"{row_cells[idx]} {txt}".strip() if row_cells[idx] else txt

        if any(row_cells):
            rows.append(row_cells)

    if len(rows) < 2:
        return None
    return {
        "caption": caption,
        "headers": headers,
        "header_hierarchy": hierarchy,
        "rows": rows,
        "row_count": len(rows) + 1,
        "column_count": len(headers),
        "bbox": [
            min(float(l["bbox"][0]) for l in lines_in_region),
            min_y,
            max(float(l["bbox"][2]) for l in lines_in_region),
            max_y,
        ],
    }


def extract_page_tables(
    page: Any,
    *,
    page_lines: list[dict[str, Any]],
    page_number: int,
    chart_bboxes: list[tuple[float, float, float, float]],
) -> tuple[list[ExtractedItem], list[tuple[float, float, float, float]], list[dict[str, Any]]]:
    """Extract genuine tables (lines + caption-guided booktabs), captions, and table_row items."""
    items: list[ExtractedItem] = []
    accepted_bboxes: list[tuple[float, float, float, float]] = []

    def _inside_charts(bbox: tuple[float, float, float, float] | list[float] | None) -> bool:
        if not bbox or len(bbox) != 4 or not chart_bboxes:
            return False
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        return any(
            cb[0] - 8 <= cx <= cb[2] + 8 and cb[1] - 8 <= cy <= cb[3] + 8
            for cb in chart_bboxes
        )

    # 1. Gather raw spans for precision superscript re-assembly inside table cells
    raw_spans: list[dict[str, Any]] = []
    try:
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for ln in block.get("lines", []):
                d = ln.get("dir", (1.0, 0.0))
                if abs(d[0]) < 0.85 or abs(d[1]) > 0.25:
                    continue
                for sp in ln.get("spans", []):
                    if (sp.get("text") or "").strip() and sp.get("bbox"):
                        raw_spans.append(sp)
    except Exception:
        pass

    # 2. Detect Table N: captions
    captions: list[dict[str, Any]] = []
    i = 0
    while i < len(page_lines):
        ln = page_lines[i]
        m = _TABLE_CAPTION_RE.match(ln["stripped"])
        if m:
            grp = [ln]
            j = i + 1
            while (
                j < len(page_lines)
                and page_lines[j]["block_idx"] == ln["block_idx"]
                and abs(float(page_lines[j]["size"]) - float(ln["size"])) <= 0.5
            ):
                grp.append(page_lines[j])
                j += 1
            cap_text = clean_extracted_text(" ".join(g["stripped"] for g in grp))
            cap_bbox = (
                min(float(g["bbox"][0]) for g in grp),
                min(float(g["bbox"][1]) for g in grp),
                max(float(g["bbox"][2]) for g in grp),
                max(float(g["bbox"][3]) for g in grp),
            )
            captions.append({"text": cap_text, "bbox": cap_bbox, "matched": False})
            i = j
        else:
            i += 1

    # 3. Horizontal rule coordinates from PDF drawings
    hlines: list[float] = []
    try:
        hlines = sorted(
            {
                round(float(d["rect"].y0), 1)
                for d in page.get_drawings()
                if d.get("rect") and d["rect"].width >= 100.0 and d["rect"].height <= 4.0
            }
        )
    except Exception:
        pass

    # 4. Lines-strategy tables first
    try:
        auto_tables = page.find_tables().tables
    except (AttributeError, RuntimeError):
        auto_tables = []

    raw_table_dicts: list[dict[str, Any]] = []
    for table in auto_tables:
        tb = tuple(getattr(table, "bbox", ()))
        if len(tb) != 4 or _inside_charts(tb):
            continue
        rows = table.extract()
        if not rows:
            continue

        # Refine cell strings using span-level assembly if cells have bounding boxes
        refined_rows: list[list[str]] = []
        cell_boxes_rows = getattr(table, "rows", None)
        for r_idx, row in enumerate(rows):
            refined_row: list[str] = []
            c_boxes = cell_boxes_rows[r_idx].cells if (cell_boxes_rows and r_idx < len(cell_boxes_rows)) else []
            for c_idx, cell in enumerate(row):
                txt = clean_extracted_text(str(cell or ""))
                if c_idx < len(c_boxes) and c_boxes[c_idx] is not None:
                    cx0, cy0, cx1, cy1 = c_boxes[c_idx]
                    in_cell = [
                        sp for sp in raw_spans
                        if (sp["bbox"][0] + sp["bbox"][2]) / 2.0 >= cx0 - 2
                        and (sp["bbox"][0] + sp["bbox"][2]) / 2.0 <= cx1 + 2
                        and (sp["bbox"][1] + sp["bbox"][3]) / 2.0 >= cy0 - 2
                        and (sp["bbox"][1] + sp["bbox"][3]) / 2.0 <= cy1 + 2
                    ]
                    if in_cell:
                        txt = _assemble_rect_text(in_cell) or txt
                refined_row.append(txt)
            refined_rows.append(refined_row)

        # Match nearest caption within 140pt vertically
        matched_cap = None
        for cap in captions:
            cy0, cy1 = cap["bbox"][1], cap["bbox"][3]
            if (0 <= tb[1] - cy1 <= 140) or (0 <= cy0 - tb[3] <= 140):
                matched_cap = cap
                break

        if should_reject_table(refined_rows, has_adjacent_caption=matched_cap is not None):
            continue

        cap_txt = matched_cap["text"] if matched_cap else ""
        if matched_cap:
            matched_cap["matched"] = True

        headers = [clean_extracted_text(h) for h in refined_rows[0]]
        data_rows = refined_rows[1:]
        raw_table_dicts.append(
            {
                "caption": cap_txt,
                "headers": headers,
                "header_hierarchy": headers,
                "rows": data_rows,
                "row_count": len(refined_rows),
                "column_count": max(map(len, refined_rows), default=0),
                "bbox": list(tb),
                "layout": "lines_table",
            }
        )
        accepted_bboxes.append(tb)

    # 5. For unmatched "Table N:" captions, extract booktabs/horizontal-rule tables
    for cap in captions:
        if cap["matched"]:
            continue
        cy0, cy1 = cap["bbox"][1], cap["bbox"][3]
        # Candidate horizontal rule cluster directly below caption (within 40pt)
        below_rules = [y for y in hlines if cy1 - 2.0 <= y <= cy1 + 320.0]
        # Filter to contiguous table rule cluster (break on gap > 140pt)
        clustered_rules: list[float] = []
        for yr in below_rules:
            if not clustered_rules or yr - clustered_rules[-1] <= 140.0:
                clustered_rules.append(yr)
            else:
                break

        if len(clustered_rules) >= 2:
            top_y = clustered_rules[0]
            bot_y = clustered_rules[-1]
        else:
            # Fallback band below caption until paragraph prose breaks it
            top_y = cy1 + 2.0
            bot_y = cy1 + 240.0

        # Gather non-caption spans/lines inside [top_y, bot_y]
        # Build atomic span-lines within table region (since PyMuPDF prose lines may merge adjacent table columns if close)
        region_lines: list[dict[str, Any]] = []
        try:
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                for ln in block.get("lines", []):
                    lb = ln.get("bbox")
                    if not lb:
                        continue
                    d = ln.get("dir", (1.0, 0.0))
                    if abs(d[0]) < 0.85 or abs(d[1]) > 0.25:
                        continue
                    if lb[1] >= top_y - 3.0 and lb[3] <= bot_y + 3.0:
                        if _inside_charts(lb):
                            continue
                        assembled = clean_extracted_text(assemble_spans_text(ln.get("spans", [])))
                        if assembled and not _TABLE_CAPTION_RE.match(assembled):
                            region_lines.append({"bbox": lb, "stripped": assembled})
        except Exception:
            region_lines = []

        parsed = _extract_booktabs_table_from_region(
            region_lines,
            clustered_rules,
            caption=cap["text"],
        )
        if parsed and not should_reject_table([parsed["headers"]] + parsed["rows"], has_adjacent_caption=True):
            cap["matched"] = True
            tb = tuple(parsed["bbox"])
            accepted_bboxes.append(tb)
            parsed["layout"] = "booktabs_caption_table"
            raw_table_dicts.append(parsed)

    # 6. Emit caption + table + table_row items cleanly
    for t_idx, td in enumerate(raw_table_dicts, start=1):
        cap_txt = td.get("caption", "")
        if cap_txt:
            items.append(
                ExtractedItem(
                    content_type="caption",
                    content={"text": cap_txt, "caption_for": f"table-{page_number}-{t_idx}"},
                    page_number=page_number,
                    source={"parser": "pymupdf", "bounding_box": td["bbox"]},
                )
            )
        items.append(
            ExtractedItem(
                content_type="table",
                content={
                    "caption": cap_txt,
                    "headers": td["headers"],
                    "header_hierarchy": td["header_hierarchy"],
                    "rows": td["rows"],
                    "row_count": td["row_count"],
                    "column_count": td["column_count"],
                },
                page_number=page_number,
                source={
                    "parser": "pymupdf",
                    "table_index": t_idx,
                    "layout": td.get("layout", "table"),
                    "bounding_box": td["bbox"],
                },
            )
        )
        for r_idx, row in enumerate(td["rows"], start=1):
            lin = build_linearised_table_row(td["headers"], row, caption=cap_txt)
            if lin:
                items.append(
                    ExtractedItem(
                        content_type="table_row",
                        content={
                            "text": lin,
                            "headers": td["headers"],
                            "row": row,
                            "caption": cap_txt,
                            "row_index": r_idx,
                        },
                        page_number=page_number,
                        source={
                            "parser": "pymupdf",
                            "table_index": t_idx,
                            "row_index": r_idx,
                            "bounding_box": td["bbox"],
                        },
                    )
                )

    return items, accepted_bboxes, raw_table_dicts


def extract_page_kpis_and_charts(
    page_lines: list[dict[str, Any]],
    *,
    page_number: int,
    body_size: float,
    footnotes: list[dict[str, Any]],
    table_bboxes: list[tuple[float, float, float, float]],
) -> tuple[list[ExtractedItem], set[int], list[tuple[float, float, float, float]]]:
    """Detect geometric chart series (year axis + bars) and big-number KPI cards."""
    items: list[ExtractedItem] = []
    consumed_indices: set[int] = set()
    chart_bboxes: list[tuple[float, float, float, float]] = []

    def _in_tables(bbox: tuple[float, float, float, float] | list[float] | None) -> bool:
        if not bbox or not table_bboxes:
            return False
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        return any(tb[0] - 2 <= cx <= tb[2] + 2 and tb[1] - 2 <= cy <= tb[3] + 2 for tb in table_bboxes)

    # Map footnote marker -> note text e.g. "1" -> "Dividend includes special dividend of ₹8.00 per share"
    note_map: dict[str, str] = {}
    for fn in footnotes:
        ftxt = fn.get("text", "")
        m = re.match(r"^\(?(\d{1,2})\)?\s+(.+)$", ftxt)
        if m:
            note_map[m.group(1)] = ftxt

    # 1. Detect horizontal year-tick rows for chart series
    year_lines = [
        (idx, ln)
        for idx, ln in enumerate(page_lines)
        if not _in_tables(ln.get("bbox")) and _YEAR_TICK_RE.match(ln["stripped"])
    ]
    # Cluster year ticks by horizontal row FIRST (within 5pt y), then sort left-to-right and split on x gap > 55pt
    y_rows: list[list[tuple[int, dict[str, Any]]]] = []
    for idx, ln in sorted(year_lines, key=lambda pair: float(pair[1]["bbox"][1])):
        y0 = float(ln["bbox"][1])
        if not y_rows or abs(y0 - float(y_rows[-1][0][1]["bbox"][1])) > 5.0:
            y_rows.append([(idx, ln)])
        else:
            y_rows[-1].append((idx, ln))

    year_bands: list[list[tuple[int, dict[str, Any]]]] = []
    for row in y_rows:
        row_sorted = sorted(row, key=lambda pair: float(pair[1]["bbox"][0]))
        cur_band: list[tuple[int, dict[str, Any]]] = []
        for idx, ln in row_sorted:
            x0 = float(ln["bbox"][0])
            if not cur_band:
                cur_band = [(idx, ln)]
            else:
                prev_x1 = float(cur_band[-1][1]["bbox"][2])
                if 2.0 <= x0 - prev_x1 <= 55.0:
                    cur_band.append((idx, ln))
                else:
                    year_bands.append(cur_band)
                    cur_band = [(idx, ln)]
        if cur_band:
            year_bands.append(cur_band)

    for band in year_bands:
        if len(band) < 2 or any(idx in consumed_indices for idx, _ in band):
            continue
        ax_x0 = min(float(ln["bbox"][0]) for _, ln in band)
        ax_x1 = max(float(ln["bbox"][2]) for _, ln in band)
        ax_y0 = min(float(ln["bbox"][1]) for _, ln in band)
        ax_y1 = max(float(ln["bbox"][3]) for _, ln in band)

        # Chart region above the year axis: [ax_x0 - 45, ax_x1 + 45], y in [ax_y0 - 180, ax_y1]
        reg_x0, reg_x1 = ax_x0 - 45.0, ax_x1 + 45.0
        reg_y0, reg_y1 = ax_y0 - 180.0, ax_y1

        region_candidates = [
            (idx, ln)
            for idx, ln in enumerate(page_lines)
            if idx not in consumed_indices
            and not _in_tables(ln.get("bbox"))
            and reg_x0 <= (float(ln["bbox"][0]) + float(ln["bbox"][2])) / 2.0 <= reg_x1
            and reg_y0 <= float(ln["bbox"][1]) <= ax_y0 - 3.0
        ]

        # Match each year tick to nearest value span directly above it
        series_points: list[tuple[str, str]] = []
        used_vals: set[int] = set()
        for t_idx, t_ln in band:
            t_mid = (float(t_ln["bbox"][0]) + float(t_ln["bbox"][2])) / 2.0
            best_cand: tuple[float, int, str] | None = None
            for c_idx, c_ln in region_candidates:
                if c_idx in used_vals:
                    continue
                val_txt = c_ln["stripped"]
                if not re.match(r"^-?\d[\d,]*(?:\.\d+)?%?(?:\(\d{1,2}\))?$", val_txt):
                    continue
                c_mid = (float(c_ln["bbox"][0]) + float(c_ln["bbox"][2])) / 2.0
                dx = abs(c_mid - t_mid)
                dy = ax_y0 - float(c_ln["bbox"][3])
                if dx <= 28.0 and 2.0 <= dy <= 125.0:
                    dist = dx + dy * 0.15
                    if best_cand is None or dist < best_cand[0]:
                        best_cand = (dist, c_idx, val_txt)
            if best_cand:
                used_vals.add(best_cand[1])
                series_points.append((t_ln["stripped"], best_cand[2]))

        if len(series_points) < 2:
            continue

        # Locate unit & chart title above the chart bars
        unit_txt = ""
        title_txt = ""
        unit_idx: int | None = None
        title_candidates: list[tuple[int, dict[str, Any]]] = []
        for c_idx, c_ln in sorted(region_candidates, key=lambda pair: float(pair[1]["bbox"][1])):
            if c_idx in used_vals:
                continue
            ct = c_ln["stripped"]
            if _KPI_UNIT_RE.match(ct):
                unit_txt = ct
                unit_idx = c_idx
            elif not re.match(r"^-?\d[\d,]*(?:\.\d+)?%?(?:\(\d{1,2}\))?$", ct) and len(ct.split()) <= 8:
                title_candidates.append((c_idx, c_ln))

        if title_candidates:
            # Prefer nearest non-unit label above chart bars
            t_idx_pick, t_ln_pick = title_candidates[-1]
            title_txt = clean_extracted_text(t_ln_pick["stripped"])
            consumed_indices.add(t_idx_pick)

        if unit_idx is not None:
            consumed_indices.add(unit_idx)
        consumed_indices.update(idx for idx, _ in band)
        consumed_indices.update(used_vals)

        chart_bbox = (
            min(ax_x0, reg_x0 + 20.0),
            max(0.0, ax_y0 - 150.0),
            max(ax_x1, reg_x1 - 20.0),
            ax_y1 + 4.0,
        )
        chart_bboxes.append(chart_bbox)

        label_head = f"{title_txt} ({unit_txt})" if (title_txt and unit_txt) else (title_txt or "Chart Series")
        series_str = "; ".join(f"{yr} {val}" for yr, val in series_points)
        full_txt = f"{label_head}: {series_str}"
        items.append(
            ExtractedItem(
                content_type="chart_series",
                content={
                    "text": full_txt,
                    "title": title_txt,
                    "unit": unit_txt,
                    "series": [{"label": yr, "value": val} for yr, val in series_points],
                },
                page_number=page_number,
                source={"parser": "pymupdf", "layout": "chart_series", "bounding_box": list(chart_bbox)},
            )
        )

    # 2. Detect large-number KPI callout pairs (value + adjacent descriptor label)
    min_kpi_size = max(16.0, body_size * 1.6)
    for idx, ln in enumerate(page_lines):
        if idx in consumed_indices or _in_tables(ln.get("bbox")):
            continue
        sz = float(ln["size"])
        val_txt = clean_extracted_text(ln["stripped"])
        if sz < min_kpi_size or not re.search(r"\d", val_txt) or len(val_txt.split()) > 6:
            continue
        if not _NUMERIC_TOKEN_RE.match(val_txt) and not re.search(r"(?:%|cr|₹|\$)", val_txt, re.I):
            continue

        vx0, vy0, vx1, vy1 = [float(v) for v in ln["bbox"]]
        # Find label lines directly below (0 <= dy <= 45pt) or above within column tolerance
        lbl_parts: list[tuple[int, dict[str, Any]]] = []
        for l_idx, l_ln in enumerate(page_lines):
            if l_idx == idx or l_idx in consumed_indices or _in_tables(l_ln.get("bbox")):
                continue
            lx0, ly0, lx1, ly1 = [float(v) for v in l_ln["bbox"]]
            if float(l_ln["size"]) >= min_kpi_size:
                continue
            dy_below = ly0 - vy1
            if -4.0 <= dy_below <= 38.0 and abs(lx0 - vx0) <= 28.0:
                lbl_parts.append((l_idx, l_ln))

        if not lbl_parts:
            continue

        lbl_parts.sort(key=lambda pair: float(pair[1]["bbox"][1]))
        lbl_txt = clean_extracted_text(" ".join(p[1]["stripped"] for p in lbl_parts))
        if not lbl_txt:
            continue

        consumed_indices.add(idx)
        for l_idx, _ in lbl_parts:
            consumed_indices.add(l_idx)

        note_suffix = ""
        fn_m = re.search(r"\((\d{1,2})\)\s*$", lbl_txt)
        if fn_m and fn_m.group(1) in note_map:
            note_suffix = f" [Note: {note_map[fn_m.group(1)]}]"

        kpi_text = f"{lbl_txt}: {val_txt}{note_suffix}"
        items.append(
            ExtractedItem(
                content_type="kpi",
                content={
                    "text": kpi_text,
                    "label": lbl_txt,
                    "value": val_txt,
                },
                page_number=page_number,
                source={"parser": "pymupdf", "layout": "kpi_card", "bounding_box": ln["bbox"]},
            )
        )

    return items, consumed_indices, chart_bboxes
