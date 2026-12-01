"""Structure-preserving XLSX extractor (M3): cached formula values, formats, multi-table regions, merged banners, hidden sheets, charts, and images."""
from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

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

MAX_XLSX_ROWS_PER_SHEET = 5000
_TOTAL_ROW_RE = re.compile(r"^(?:grand\s+)?total\b|^sub-?total\b", re.IGNORECASE)


def _cell_value(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _format_cell_display(value: Any, number_format: str | None) -> str:
    """Format an evaluated Excel cell value respecting %, thousands commas, currencies, and dates."""
    if value is None:
        return ""
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y-%m-%d") if isinstance(value, datetime) else value.isoformat()
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        fmt = str(number_format or "General")
        if "%" in fmt:
            pct = float(value) * 100.0
            dec_m = re.search(r"\.(0+)", fmt)
            decs = len(dec_m.group(1)) if dec_m else 1
            return f"{pct:,.{decs}f}%"
        currency = ""
        for sym in ("₹", "$", "€", "£"):
            if sym in fmt:
                currency = sym
                break
        if isinstance(value, float) and not value.is_integer():
            dec_m = re.search(r"\.(0+)", fmt)
            decs = len(dec_m.group(1)) if dec_m else 2
            num_str = f"{value:,.{decs}f}"
        else:
            num_str = f"{int(round(value)):,}"
        return f"{currency}{num_str}"
    return clean_extracted_text(str(value))


def _merged_top_left_map(worksheet: Any) -> tuple[dict[tuple[int, int], tuple[int, int, int, int]], set[tuple[int, int]]]:
    """Map merged top-left coords to bounds and return shadow (non-top-left) coords."""
    merged_bounds: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    merged_shadows: set[tuple[int, int]] = set()
    try:
        for mr in worksheet.merged_cells.ranges:
            merged_bounds[(mr.min_row, mr.min_col)] = (mr.min_row, mr.min_col, mr.max_row, mr.max_col)
            for r in range(mr.min_row, mr.max_row + 1):
                for c in range(mr.min_col, mr.max_col + 1):
                    if (r, c) != (mr.min_row, mr.min_col):
                        merged_shadows.add((r, c))
    except Exception:
        pass
    return merged_bounds, merged_shadows


def _detect_contiguous_regions(
    worksheet: Any,
    *,
    max_row: int,
    max_col: int,
) -> list[tuple[int, int, int, int]]:
    """Find contiguous non-empty rectangular table blocks (splitting on completely blank rows/cols)."""
    if max_row <= 0 or max_col <= 0:
        return []

    non_empty_coords: set[tuple[int, int]] = set()
    for r in range(1, max_row + 1):
        for c in range(1, max_col + 1):
            if worksheet.cell(row=r, column=c).value is not None:
                non_empty_coords.add((r, c))
    if not non_empty_coords:
        return []

    visited: set[tuple[int, int]] = set()
    components: list[tuple[int, int, int, int]] = []
    for coord in sorted(non_empty_coords):
        if coord in visited:
            continue
        stack = [coord]
        visited.add(coord)
        min_r = max_r = coord[0]
        min_c = max_c = coord[1]
        while stack:
            cr, cc = stack.pop()
            min_r, max_r = min(min_r, cr), max(max_r, cr)
            min_c, max_c = min(min_c, cc), max(max_c, cc)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cr + dr, cc + dc)
                if nb in non_empty_coords and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        components.append((min_r, min_c, max_r, max_c))

    # Merge components that occupy overlapping columns cleanly ONLY when separated by 0 blank rows,
    # Wait: keep distinct tables/notes separate! Filter to multi-row x multi-col table regions.
    return components


def _extract_xlsx_sheet(
    worksheet: Any,
    formula_ws: Any | None = None,
    *,
    get_column_letter: Any,
    range_boundaries: Any,
    described_images: int,
    warnings: list[str],
    dropped_out: list[DroppedItem],
) -> tuple[list[ExtractedItem], int]:
    sheet_items: list[ExtractedItem] = []
    capped_max_row = min(int(worksheet.max_row or 0), MAX_XLSX_ROWS_PER_SHEET)
    if int(worksheet.max_row or 0) > MAX_XLSX_ROWS_PER_SHEET:
        msg = f"Sheet '{worksheet.title}' truncated at {MAX_XLSX_ROWS_PER_SHEET} rows (had {worksheet.max_row})."
        warnings.append(msg)
        dropped_out.append(
            DroppedItem(reason="sheet_row_cap", content_type="worksheet", text_preview=msg, sheet_name=worksheet.title)
        )

    table_ranges = [table.ref for table in worksheet.tables.values()]
    sheet_items.append(
        ExtractedItem(
            content_type="worksheet",
            content={
                "name": worksheet.title,
                "max_row": worksheet.max_row,
                "max_column": worksheet.max_column,
                "tables": table_ranges,
            },
            sheet_name=worksheet.title,
            source={"parser": "openpyxl"},
        )
    )

    merged_bounds, _ = _merged_top_left_map(worksheet)
    table_header_lookup: dict[tuple[int, int], list[str]] = {}
    table_caption_lookup: dict[tuple[int, int], str] = {}

    def _emit_table_region(
        *,
        min_col: int,
        min_row: int,
        max_col: int,
        max_row: int,
        table_name: str | None = None,
        cell_ref: str,
        detection_mode: str,
        table_index: int | None = None,
    ) -> None:
        # Check if row 1 of the region is a banner title (e.g. "Q1 FY2024 Regional Targets (INR)")
        caption = ""
        row1_non_empty = [
            (c, worksheet.cell(row=min_row, column=c).value)
            for c in range(min_col, max_col + 1)
            if worksheet.cell(row=min_row, column=c).value is not None
        ]
        if (
            max_row - min_row >= 2
            and max_col > min_col
            and len(row1_non_empty) == 1
        ):
            caption = clean_extracted_text(str(row1_non_empty[0][1]))
            min_row += 1

        raw_rows: list[list[Any]] = []
        display_rows: list[list[str]] = []
        for r in range(min_row, max_row + 1):
            r_raw: list[Any] = []
            r_disp: list[str] = []
            for c in range(min_col, max_col + 1):
                cell = worksheet.cell(row=r, column=c)
                val = _cell_value(cell.value)
                fmt = getattr(cell, "number_format", None)
                r_raw.append(val)
                r_disp.append(_format_cell_display(cell.value, fmt))
            raw_rows.append(r_raw)
            display_rows.append(r_disp)

        if len(raw_rows) < 2:
            return
        headers = [clean_extracted_text(str(h)) if h is not None else "" for h in raw_rows[0]]
        data_disp_rows = display_rows[1:]
        data_raw_rows = raw_rows[1:]

        # Linearize rows with Sheet, optional Caption, and Header context
        linearized_rows: list[str] = []
        for offset, (d_row, r_row) in enumerate(zip(data_disp_rows, data_raw_rows), start=1):
            abs_row = min_row + offset
            table_header_lookup[(abs_row, min_col)] = headers
            if caption:
                table_caption_lookup[(abs_row, min_col)] = caption
            pairs = []
            for idx, d_val in enumerate(d_row):
                if not d_val:
                    continue
                hdr = headers[idx] if idx < len(headers) and headers[idx] else f"Column {idx + 1}"
                pairs.append(f"{hdr}: {d_val}")
            if pairs:
                prefix = f"Sheet {worksheet.title}" + (f" ({caption})" if caption else "")
                is_tot = any(_TOTAL_ROW_RE.match(str(v or "")) for v in r_row[:1])
                tag = " [TOTAL]" if is_tot else ""
                linearized_rows.append(f"{prefix}{tag} | " + " | ".join(pairs))

        tbl_content: dict[str, Any] = {
            "headers": headers,
            "rows": data_disp_rows,
            "raw_rows": data_raw_rows,
            "linearized_rows": linearized_rows,
            "row_count": len(raw_rows),
            "column_count": max(map(len, raw_rows), default=0),
        }
        if caption:
            tbl_content["caption"] = caption
        if table_name:
            tbl_content["name"] = table_name

        src: dict[str, Any] = {"parser": "openpyxl", "table_detection": detection_mode}
        if table_index is not None:
            src["table_index"] = table_index
        sheet_items.append(
            ExtractedItem(
                content_type="table",
                content=tbl_content,
                sheet_name=worksheet.title,
                cell_reference=cell_ref,
                source=src,
            )
        )

    # 1. Explicit Excel tables
    for table_index, table in enumerate(worksheet.tables.values(), start=1):
        min_column, min_row, max_column, max_row = range_boundaries(table.ref)
        _emit_table_region(
            min_col=min_column,
            min_row=min_row,
            max_col=max_column,
            max_row=min(max_row, capped_max_row),
            table_name=table.displayName,
            cell_ref=table.ref,
            detection_mode="explicit_table",
            table_index=table_index,
        )

    # 2. Contiguous 2D table detection (splits multi-table sheets cleanly!)
    if not table_ranges and capped_max_row > 0 and int(worksheet.max_column or 0) > 0:
        regions = _detect_contiguous_regions(
            worksheet,
            max_row=capped_max_row,
            max_col=int(worksheet.max_column or 0),
        )
        for min_r, min_c, max_r, max_c in regions:
            if max_r > min_r and max_c > min_c:
                # Require most rows to have >= 2 non-empty values (or allow 1-cell banner title row at top)
                row_counts = [
                    sum(1 for c in range(min_c, max_c + 1) if worksheet.cell(row=r, column=c).value is not None)
                    for r in range(min_r, max_r + 1)
                ]
                body_counts = row_counts[1:] if len(row_counts) >= 3 and row_counts[0] == 1 else row_counts
                if body_counts and all(cnt >= 2 for cnt in body_counts):
                    ref = f"{get_column_letter(min_c)}{min_r}:{get_column_letter(max_c)}{max_r}"
                    _emit_table_region(
                        min_col=min_c,
                        min_row=min_r,
                        max_col=max_c,
                        max_row=max_r,
                        cell_ref=ref,
                        detection_mode="inferred_used_range",
                    )

    # 3. Emit per-row items with evaluated formatted values, formula metadata, total tags & linearised text
    for row in worksheet.iter_rows(max_row=capped_max_row):
        row_num = row[0].row
        cells = []
        for cell in row:
            if cell.value is None:
                continue
            eval_val = _cell_value(cell.value)
            fmt = getattr(cell, "number_format", None)
            formatted = _format_cell_display(cell.value, fmt)
            cell_dict: dict[str, Any] = {
                "reference": cell.coordinate,
                "column": cell.column,
                "value": eval_val,
                "formatted": formatted,
            }
            if formula_ws is not None:
                raw_formula = formula_ws.cell(row=cell.row, column=cell.column).value
                if isinstance(raw_formula, str) and raw_formula.startswith("="):
                    cell_dict["formula"] = raw_formula
            cells.append(cell_dict)

        if not cells:
            continue

        cell_references = [c["reference"] for c in cells]
        is_total = bool(cells and _TOTAL_ROW_RE.match(str(cells[0].get("value") or ""))) or any(
            isinstance(c.get("formula"), str) and "=SUM(" in c["formula"].upper() for c in cells
        )

        # Match row to table headers if aligned
        matched_headers = None
        matched_cap = ""
        first_col = cells[0]["column"]
        if (row_num, first_col) in table_header_lookup:
            matched_headers = table_header_lookup[(row_num, first_col)]
            matched_cap = table_caption_lookup.get((row_num, first_col), "")

        if matched_headers:
            col_offset = first_col
            pairs = []
            for c in cells:
                idx = c["column"] - col_offset
                hdr = matched_headers[idx] if 0 <= idx < len(matched_headers) and matched_headers[idx] else c["reference"]
                if c["formatted"]:
                    pairs.append(f"{hdr}: {c['formatted']}")
            prefix = f"Sheet {worksheet.title}" + (f" ({matched_cap})" if matched_cap else "")
            if is_total:
                prefix += " [TOTAL]"
            lin_txt = f"{prefix} | " + " | ".join(pairs) if pairs else ""
        else:
            lin_txt = f"Sheet {worksheet.title} (Row {row_num}) | " + " | ".join(c["formatted"] for c in cells if c["formatted"])

        sheet_items.append(
            ExtractedItem(
                content_type="row",
                content={
                    "row_number": row_num,
                    "cells": cells,
                    "text": lin_txt,
                    "is_total": is_total,
                },
                sheet_name=worksheet.title,
                cell_reference=f"{cell_references[0]}:{cell_references[-1]}",
                source={"parser": "openpyxl"},
            )
        )

    # 4. Native XLSX Charts -> chart_series (resolving category & value cell references where available)
    for chart_index, chart in enumerate(worksheet._charts, start=1):
        anchor = chart.anchor
        cell_reference = None
        if hasattr(anchor, "_from"):
            cell_reference = worksheet.cell(
                row=anchor._from.row + 1,
                column=anchor._from.col + 1,
            ).coordinate
        chart_title = ""
        try:
            if getattr(chart, "title", None) is not None:
                chart_title = clean_extracted_text(str(chart.title))
        except Exception:
            chart_title = ""

        series_summaries: list[str] = []
        for s in getattr(chart, "series", []):
            vals: list[str] = []
            cats: list[str] = []
            try:
                num_ref = getattr(getattr(s, "val", None), "numRef", None)
                if num_ref and getattr(num_ref, "f", None) and "!" in num_ref.f:
                    rng = num_ref.f.split("!")[-1].replace("$", "")
                    mc, mr, xc, xr = range_boundaries(rng)
                    for rr in range(mr, xr + 1):
                        for cc in range(mc, xc + 1):
                            vals.append(_format_cell_display(worksheet.cell(rr, cc).value, worksheet.cell(rr, cc).number_format))
                cat_ref = getattr(getattr(s, "cat", None), "strRef", None) or getattr(getattr(s, "cat", None), "numRef", None)
                if cat_ref and getattr(cat_ref, "f", None) and "!" in cat_ref.f:
                    rng = cat_ref.f.split("!")[-1].replace("$", "")
                    mc, mr, xc, xr = range_boundaries(rng)
                    for rr in range(mr, xr + 1):
                        for cc in range(mc, xc + 1):
                            cats.append(_format_cell_display(worksheet.cell(rr, cc).value, worksheet.cell(rr, cc).number_format))
            except Exception:
                pass
            if vals:
                pts = "; ".join(f"{cats[i] if i < len(cats) else i + 1} {v}" for i, v in enumerate(vals))
                series_summaries.append(pts)

        summary_txt = f"Sheet {worksheet.title} chart {chart_title or chart_index}: " + " | ".join(series_summaries) if series_summaries else f"Sheet {worksheet.title} chart {chart_index}"
        sheet_items.append(
            ExtractedItem(
                content_type="chart_reference",
                content={
                    "reference": f"{worksheet.title}-chart-{chart_index}",
                    "text": summary_txt,
                    "title": chart_title,
                },
                sheet_name=worksheet.title,
                cell_reference=cell_reference,
                source={"parser": "openpyxl", "chart_index": chart_index},
            )
        )

    # 5. Embedded images + SHA-256 cached Vision
    seen_img_hashes: set[str] = set()
    for image_index, image in enumerate(worksheet._images, start=1):
        anchor = image.anchor
        cell_reference = None
        if hasattr(anchor, "_from"):
            cell_reference = worksheet.cell(
                row=anchor._from.row + 1,
                column=anchor._from.col + 1,
            ).coordinate
        image_bytes = image._data()
        img_hash = hashlib.sha256(image_bytes).hexdigest()[:16]
        content: dict[str, Any] = {
            "reference": f"{worksheet.title}-image-{image_index}",
            "image_hash": img_hash,
        }
        if (
            img_hash not in seen_img_hashes
            and vision_enabled()
            and should_describe_image(image.width, image.height, described_images)
        ):
            seen_img_hashes.add(img_hash)
            described_images += 1
            mime_type = "image/jpeg" if image.format == "jpeg" else f"image/{image.format}"
            description = describe_image(image_bytes, mime_type)
            if description:
                content["description"] = f"[AI-generated] {description}"
                sheet_items.append(
                    ExtractedItem(
                        content_type="figure_description",
                        content={
                            "text": f"[AI-generated] {description}",
                            "reference": content["reference"],
                            "ai_generated": True,
                            "exclude_from_citation_default": True,
                        },
                        sheet_name=worksheet.title,
                        cell_reference=cell_reference,
                        source={"parser": "openpyxl", "image_index": image_index},
                    )
                )
        sheet_items.append(
            ExtractedItem(
                content_type="image_reference",
                content=content,
                sheet_name=worksheet.title,
                cell_reference=cell_reference,
                source={
                    "parser": "openpyxl",
                    "image_index": image_index,
                    "dimensions": {"width": image.width, "height": image.height},
                },
            )
        )
    return sheet_items, described_images


def extract_xlsx(file_path: Path) -> ExtractedItemList:
    try:
        from openpyxl import load_workbook
        from openpyxl.utils import get_column_letter
        from openpyxl.utils.cell import range_boundaries
    except ImportError as error:
        raise ProcessingError("XLSX processing requires OpenPyXL.") from error
    try:
        if file_path.stat().st_size == 0:
            raise ProcessingError("The XLSX file is empty (0 bytes).")
        workbook = load_workbook(file_path, read_only=False, data_only=True)
        formula_wb = load_workbook(file_path, read_only=False, data_only=False)
    except ProcessingError:
        raise
    except Exception as error:
        raise ProcessingError("The XLSX file is corrupted or could not be opened.") from error

    items: ExtractedItemList = ExtractedItemList()
    described_images = 0
    try:
        for worksheet in workbook.worksheets:
            if getattr(worksheet, "sheet_state", "visible") != "visible":
                items.dropped_items.append(
                    DroppedItem(
                        reason="hidden_sheet",
                        content_type="worksheet",
                        text_preview=f"Hidden sheet '{worksheet.title}' skipped",
                        sheet_name=worksheet.title,
                    )
                )
                continue
            formula_ws = formula_wb[worksheet.title] if worksheet.title in formula_wb.sheetnames else None
            try:
                sheet_items, described_images = _extract_xlsx_sheet(
                    worksheet,
                    formula_ws,
                    get_column_letter=get_column_letter,
                    range_boundaries=range_boundaries,
                    described_images=described_images,
                    warnings=items.warnings,
                    dropped_out=items.dropped_items,
                )
                items.extend(sheet_items)
            except Exception as sheet_err:
                items.warnings.append(
                    f"Sheet '{worksheet.title}' skipped due to extraction error: {sheet_err}"
                )
                items.dropped_items.append(
                    DroppedItem(
                        reason="sheet_error",
                        content_type="worksheet",
                        text_preview=str(sheet_err),
                        sheet_name=worksheet.title,
                    )
                )
    finally:
        workbook.close()
        formula_wb.close()
    return items
