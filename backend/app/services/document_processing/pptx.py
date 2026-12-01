"""Structure-preserving PPTX extractor (M3): reading order, groups, title fallback, lists, tables + rows, charts, speaker notes, SmartArt, and images."""
from __future__ import annotations

import hashlib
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

_A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def _shape_max_font_pt(shape: Any) -> float | None:
    if not getattr(shape, "has_text_frame", False):
        return None
    pts = [
        float(run.font.size.pt)
        for p in shape.text_frame.paragraphs
        for run in p.runs
        if getattr(run.font, "size", None) is not None
    ]
    return max(pts) if pts else None


def _detect_slide_title_shape(slide: Any, flat_shapes: list[Any]) -> tuple[Any | None, str]:
    title_shape = getattr(slide.shapes, "title", None)
    if title_shape is not None and getattr(title_shape, "has_text_frame", False):
        txt = clean_extracted_text(title_shape.text_frame.text)
        if txt:
            return title_shape, txt

    # Geometry/style fallback when slides use styled text boxes instead of Title placeholders
    slide_h = float(getattr(slide, "slide_height", 6858000) or 6858000)
    candidates: list[tuple[float, Any, str]] = []
    body_pts = [
        _shape_max_font_pt(sh)
        for sh in flat_shapes
        if getattr(sh, "has_text_frame", False)
    ]
    non_null_pts = [p for p in body_pts if p is not None]
    min_pt = min(non_null_pts) if non_null_pts else 18.0

    for sh in flat_shapes:
        if not getattr(sh, "has_text_frame", False):
            continue
        txt = clean_extracted_text(sh.text_frame.text)
        if not txt or len(txt.splitlines()) > 2 or len(txt.split()) > 16:
            continue
        top = float(getattr(sh, "top", 0) or 0)
        max_pt = _shape_max_font_pt(sh) or 0.0
        if top <= slide_h * 0.45 and (max_pt >= 22.0 or (max_pt > min_pt + 2.0)):
            candidates.append((top, sh, txt))

    if candidates:
        candidates.sort(key=lambda c: c[0])
        return candidates[0][1], candidates[0][2]
    return None, ""


def _flatten_shapes_in_reading_order(shapes: Any, MSO_SHAPE_TYPE: Any) -> list[Any]:
    """Flatten group shapes and sort top-to-bottom then left-to-right."""
    ordered = sorted(
        list(shapes),
        key=lambda s: (int(getattr(s, "top", 0) or 0), int(getattr(s, "left", 0) or 0)),
    )
    out: list[Any] = []
    for sh in ordered:
        if getattr(sh, "shape_type", None) == MSO_SHAPE_TYPE.GROUP and hasattr(sh, "shapes"):
            out.extend(_flatten_shapes_in_reading_order(sh.shapes, MSO_SHAPE_TYPE))
        else:
            out.append(sh)
    return out


def _extract_smartart_text(shape: Any) -> str:
    """Extract fallback DrawingML a:t text nodes from SmartArt/Diagram XML if available."""
    try:
        el = shape._element
        texts = [t.text.strip() for t in el.findall(f".//{_A_NS}t") if t.text and t.text.strip()]
        return clean_extracted_text(" | ".join(texts))
    except Exception:
        return ""


def _extract_native_chart_series(chart: Any) -> list[dict[str, Any]]:
    """Extract category labels paired with numeric series values from a native PPTX chart."""
    extracted: list[dict[str, Any]] = []
    try:
        plot = chart.plots[0] if chart.plots else None
        categories = [str(c.label) for c in plot.categories] if plot and getattr(plot, "categories", None) else []
        for s in chart.series:
            vals = list(getattr(s, "values", []) or [])
            points = []
            for idx, v in enumerate(vals):
                cat = categories[idx] if idx < len(categories) else f"Item {idx + 1}"
                points.append({"label": cat, "value": v})
            extracted.append({"name": s.name or "Series", "points": points})
    except Exception:
        for s in getattr(chart, "series", []):
            extracted.append({"name": getattr(s, "name", "Series"), "points": []})
    return extracted


def _extract_pptx_slide(
    slide: Any,
    *,
    slide_number: int,
    described_images: int,
    MSO_SHAPE_TYPE: Any,
) -> tuple[list[ExtractedItem], int]:
    items: list[ExtractedItem] = []
    flat_shapes = _flatten_shapes_in_reading_order(slide.shapes, MSO_SHAPE_TYPE)
    title_shape, slide_title_text = _detect_slide_title_shape(slide, flat_shapes)

    if slide_title_text:
        items.append(
            ExtractedItem(
                content_type="slide_title",
                content={"text": slide_title_text, "heading_level": 1},
                slide_number=slide_number,
                source={
                    "parser": "python-pptx",
                    "shape_id": getattr(title_shape, "shape_id", None),
                },
            )
        )

    seen_img_hashes: set[str] = set()
    for shape_index, shape in enumerate(flat_shapes, start=1):
        if shape is title_shape:
            continue

        if getattr(shape, "has_text_frame", False):
            # Preserve paragraph/bullet structure cleanly
            para_lines: list[tuple[bool, str]] = []
            for paragraph in shape.text_frame.paragraphs:
                ptxt = clean_extracted_text(paragraph.text)
                if not ptxt:
                    continue
                is_bullet = getattr(paragraph, "level", 0) > 0 or len(shape.text_frame.paragraphs) > 1
                para_lines.append((is_bullet, ptxt))

            if len(para_lines) == 1:
                items.append(
                    ExtractedItem(
                        content_type="paragraph",
                        content={"text": para_lines[0][1]},
                        slide_number=slide_number,
                        source={"parser": "python-pptx", "shape_id": shape.shape_id},
                    )
                )
            elif len(para_lines) > 1:
                combined = "\n".join(txt for _, txt in para_lines)
                items.append(
                    ExtractedItem(
                        content_type="list_item" if all(b for b, _ in para_lines) else "paragraph",
                        content={"text": combined},
                        slide_number=slide_number,
                        source={"parser": "python-pptx", "shape_id": shape.shape_id},
                    )
                )

        if getattr(shape, "has_table", False):
            rows = [
                [clean_extracted_text(" ".join(cell.text.split())) for cell in row.cells]
                for row in shape.table.rows
            ]
            if rows:
                headers = rows[0]
                data_rows = rows[1:]
                items.append(
                    ExtractedItem(
                        content_type="table",
                        content={
                            "caption": slide_title_text,
                            "headers": headers,
                            "rows": data_rows,
                            "row_count": len(rows),
                            "column_count": max(map(len, rows), default=0),
                        },
                        slide_number=slide_number,
                        source={"parser": "python-pptx", "shape_id": shape.shape_id},
                    )
                )
                prefix = f"Slide {slide_number} ({slide_title_text})" if slide_title_text else f"Slide {slide_number}"
                for r_idx, r in enumerate(data_rows, start=1):
                    pairs = []
                    for c_i, val in enumerate(r):
                        if not val:
                            continue
                        hdr = headers[c_i] if c_i < len(headers) and headers[c_i] else f"Column {c_i + 1}"
                        pairs.append(f"{hdr}: {val}")
                    if pairs:
                        items.append(
                            ExtractedItem(
                                content_type="table_row",
                                content={
                                    "text": f"{prefix} | " + " | ".join(pairs),
                                    "row_index": r_idx,
                                    "headers": headers,
                                    "cells": r,
                                    "caption": slide_title_text,
                                },
                                slide_number=slide_number,
                                source={"parser": "python-pptx", "shape_id": shape.shape_id},
                            )
                        )

        if getattr(shape, "has_chart", False):
            chart = shape.chart
            chart_title = ""
            try:
                if getattr(chart, "has_title", False) and chart.chart_title and chart.chart_title.has_text_frame:
                    chart_title = clean_extracted_text(chart.chart_title.text_frame.text)
            except Exception:
                chart_title = ""
            series_data = _extract_native_chart_series(chart)
            series_texts = []
            for sd in series_data:
                if sd["points"]:
                    pts_str = "; ".join(f"{pt['label']} {pt['value']}" for pt in sd["points"])
                    series_texts.append(f"{sd['name']}: {pts_str}")
                elif sd["name"]:
                    series_texts.append(str(sd["name"]))
            summary_text = (
                f"{chart_title or slide_title_text or 'Chart'}: " + " | ".join(series_texts)
                if series_texts
                else (chart_title or f"Slide {slide_number} chart")
            )
            items.append(
                ExtractedItem(
                    content_type="chart_series",
                    content={
                        "text": summary_text,
                        "reference": f"slide-{slide_number}-chart-{shape_index}",
                        "chart_type": str(chart.chart_type),
                        "title": chart_title or slide_title_text,
                        "series": series_data,
                    },
                    slide_number=slide_number,
                    source={"parser": "python-pptx", "shape_id": shape.shape_id},
                )
            )
        elif (
            getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.DIAGRAM
            and not getattr(shape, "has_table", False)
        ):
            sa_text = _extract_smartart_text(shape)
            diag_content: dict[str, Any] = {"reference": f"slide-{slide_number}-diagram-{shape_index}"}
            if sa_text:
                diag_content["text"] = sa_text
            items.append(
                ExtractedItem(
                    content_type="diagram_reference",
                    content=diag_content,
                    slide_number=slide_number,
                    source={"parser": "python-pptx", "shape_id": shape.shape_id},
                )
            )

        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE:
            image = shape.image
            width, height = image.size
            alt_text = clean_extracted_text(getattr(shape, "name", "") or "")
            try:
                nv = shape._element.nvPicPr.cNvPr
                descr = nv.attrib.get("descr", "") or nv.attrib.get("title", "")
                if descr.strip():
                    alt_text = clean_extracted_text(descr)
            except Exception:
                pass
            img_hash = hashlib.sha256(image.blob).hexdigest()[:16]
            content: dict[str, Any] = {
                "reference": f"slide-{slide_number}-image-{shape_index}",
                "image_hash": img_hash,
            }
            if alt_text and not alt_text.lower().startswith("picture "):
                content["alt_text"] = alt_text
            if (
                img_hash not in seen_img_hashes
                and vision_enabled()
                and should_describe_image(width, height, described_images)
            ):
                seen_img_hashes.add(img_hash)
                described_images += 1
                description = describe_image(image.blob, image.content_type)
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
                            slide_number=slide_number,
                            source={"parser": "python-pptx", "shape_id": shape.shape_id},
                        )
                    )
            items.append(
                ExtractedItem(
                    content_type="image_reference",
                    content=content,
                    slide_number=slide_number,
                    source={
                        "parser": "python-pptx",
                        "shape_id": shape.shape_id,
                        "dimensions": {"width": width, "height": height},
                    },
                )
            )

    # Extract Speaker Notes (always tagged with slide_number!)
    if getattr(slide, "has_notes_slide", False):
        try:
            notes_tf = slide.notes_slide.notes_text_frame
            notes_text = clean_extracted_text(notes_tf.text if notes_tf else "")
            if notes_text:
                prefix = f"Slide {slide_number} ({slide_title_text}) speaker notes" if slide_title_text else f"Slide {slide_number} speaker notes"
                items.append(
                    ExtractedItem(
                        content_type="speaker_notes",
                        content={
                            "text": f"{prefix}: {notes_text}",
                            "raw_notes": notes_text,
                            "slide_title": slide_title_text,
                        },
                        slide_number=slide_number,
                        source={"parser": "python-pptx", "layout": "speaker_notes"},
                    )
                )
        except Exception:
            pass

    return items, described_images


def extract_pptx(file_path: Path) -> ExtractedItemList:
    try:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
    except ImportError as error:
        raise ProcessingError("PPTX processing requires python-pptx.") from error
    try:
        if file_path.stat().st_size == 0:
            raise ProcessingError("The PPTX file is empty (0 bytes).")
        presentation = Presentation(file_path)
    except ProcessingError:
        raise
    except Exception as error:
        raise ProcessingError("The PPTX file is corrupted or could not be opened.") from error

    items: ExtractedItemList = ExtractedItemList()
    described_images = 0

    for slide_number, slide in enumerate(presentation.slides, start=1):
        try:
            slide_items, described_images = _extract_pptx_slide(
                slide,
                slide_number=slide_number,
                described_images=described_images,
                MSO_SHAPE_TYPE=MSO_SHAPE_TYPE,
            )
            items.extend(slide_items)
        except Exception as slide_err:
            items.warnings.append(f"Slide {slide_number} skipped due to extraction error: {slide_err}")
            items.dropped_items.append(
                DroppedItem(
                    reason="slide_error",
                    content_type="slide",
                    text_preview=str(slide_err),
                    slide_number=slide_number,
                )
            )
    return items
