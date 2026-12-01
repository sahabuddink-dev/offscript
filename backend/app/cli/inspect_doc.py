"""Diagnostic CLI to inspect extracted elements, bounding boxes, and dropped items.

Usage:
    PYTHONPATH=backend .venv/bin/python -m app.cli.inspect_doc <doc_id|path> [--live] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.database.connection import SessionLocal
from app.models.document import Document
from app.models.processing import DocumentContent, DocumentProcessing
from app.services.document_processing.base import (
    ExtractedItem,
    build_extraction_report,
    canonical_content_type,
    item_preview,
)
from app.services.document_processing.pipeline import _extract, _original_file_path


def _location_label(item: ExtractedItem | DocumentContent) -> str:
    if getattr(item, "page_number", None) is not None:
        return f"Page {item.page_number}"
    if getattr(item, "slide_number", None) is not None:
        return f"Slide {item.slide_number}"
    if getattr(item, "sheet_name", None):
        ref = getattr(item, "cell_reference", None)
        return f"Sheet {item.sheet_name}" + (f" ({ref})" if ref else "")
    return "Document"


def _bbox_str(source: dict[str, Any] | None) -> str:
    if not isinstance(source, dict):
        return "-"
    bbox = source.get("bounding_box") or source.get("bbox")
    if not bbox and isinstance(source.get("bounding_boxes"), list) and source["bounding_boxes"]:
        bbox = source["bounding_boxes"][0]
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            return f"[{','.join(f'{float(v):.1f}' for v in bbox)}]"
        except (TypeError, ValueError):
            return str(bbox)
    return "-"


def inspect_document(
    target: str,
    *,
    live: bool = False,
) -> dict[str, Any]:
    """Inspect a file path or document UUID and return structured diagnostic payload."""
    maybe_path = Path(target)
    doc_uuid: uuid.UUID | None = None
    try:
        doc_uuid = uuid.UUID(target)
    except ValueError:
        doc_uuid = None

    if maybe_path.exists() and maybe_path.is_file():
        file_type = maybe_path.suffix.lower().lstrip(".")
        extracted = _extract(maybe_path, file_type)
        report = build_extraction_report(extracted, file_type=file_type)
        elements = [
            {
                "order": idx,
                "location": _location_label(it),
                "type": canonical_content_type(it.content_type),
                "raw_type": it.content_type,
                "bbox": _bbox_str(it.source),
                "preview": item_preview(it),
            }
            for idx, it in enumerate(extracted)
        ]
        dropped = [d.to_dict() for d in getattr(extracted, "dropped_items", [])]
        return {
            "source": str(maybe_path),
            "mode": "file",
            "report": report,
            "elements": elements,
            "dropped_items": dropped,
        }

    if doc_uuid is None:
        raise FileNotFoundError(f"Target '{target}' is neither an existing file nor a valid UUID.")

    with SessionLocal() as db:
        doc = db.get(Document, doc_uuid)
        if doc is None:
            raise LookupError(f"Document {doc_uuid} not found in PostgreSQL.")
        job = db.get(DocumentProcessing, doc_uuid)

        if live:
            file_path = _original_file_path(doc)
            extracted = _extract(file_path, doc.file_type)
            report = build_extraction_report(extracted, file_type=doc.file_type)
            elements = [
                {
                    "order": idx,
                    "location": _location_label(it),
                    "type": canonical_content_type(it.content_type),
                    "raw_type": it.content_type,
                    "bbox": _bbox_str(it.source),
                    "preview": item_preview(it),
                }
                for idx, it in enumerate(extracted)
            ]
            dropped = [d.to_dict() for d in getattr(extracted, "dropped_items", [])]
        else:
            rows = db.scalars(
                select(DocumentContent)
                .where(DocumentContent.document_id == doc_uuid)
                .order_by(DocumentContent.content_order)
            ).all()
            as_items = [
                ExtractedItem(
                    content_type=r.content_type,
                    content=r.content,
                    source=r.source,
                    page_number=r.page_number,
                    slide_number=r.slide_number,
                    sheet_name=r.sheet_name,
                    cell_reference=r.cell_reference,
                    content_order=r.content_order,
                )
                for r in rows
            ]
            report = (
                job.extraction_report
                if job and isinstance(job.extraction_report, dict)
                else build_extraction_report(as_items, file_type=doc.file_type)
            )
            elements = [
                {
                    "order": it.content_order,
                    "location": _location_label(it),
                    "type": canonical_content_type(it.content_type),
                    "raw_type": it.content_type,
                    "bbox": _bbox_str(it.source),
                    "preview": item_preview(it),
                }
                for it in as_items
            ]
            dropped = list(report.get("dropped_items_sample") or [])

        return {
            "source": f"{doc.filename} ({doc.id})",
            "mode": "db_live" if live else "db_stored",
            "status": job.status if job else doc.status,
            "report": report,
            "elements": elements,
            "dropped_items": dropped,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect extracted elements and dropped items per page/slide/sheet."
    )
    parser.add_argument("target", help="Document UUID or path to file")
    parser.add_argument("--live", action="store_true", help="Re-run extraction on stored file instead of reading DB rows")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    payload = inspect_document(args.target, live=args.live)
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    print(f"=== OffScript Document Inspector: {payload['source']} ({payload['mode']}) ===")
    current_loc = None
    for el in payload["elements"]:
        if el["location"] != current_loc:
            current_loc = el["location"]
            print(f"\n--- {current_loc} ---")
        raw_suffix = f" ({el['raw_type']})" if el["raw_type"] != el["type"] else ""
        print(f"  [{el['order']:03d}] {el['type']}{raw_suffix} bbox={el['bbox']} | {el['preview']}")

    if payload["dropped_items"]:
        print(f"\n=== Dropped Items ({len(payload['dropped_items'])}) ===")
        for d in payload["dropped_items"]:
            print(
                f"  [{d.get('location') or '-'}] reason={d.get('reason')} "
                f"type={d.get('content_type')} bbox={d.get('bbox') or '-'} | {d.get('text_preview')}"
            )

    rep = payload["report"]
    print("\n=== Extraction Report ===")
    print(
        f"Total={rep.get('total_items')} | Tables={rep.get('tables_count')} | "
        f"Figures={rep.get('figures_count')} | Dropped={rep.get('dropped_total')}"
    )
    print(f"Counts by type: {rep.get('counts_by_type')}")
    if rep.get("dropped_counts"):
        print(f"Dropped by reason: {rep.get('dropped_counts')}")
    if rep.get("warnings"):
        print(f"Warnings: {rep.get('warnings')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
