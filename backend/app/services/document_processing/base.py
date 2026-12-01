from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


class ProcessingError(Exception):
    pass


UNIFIED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "heading",
        "paragraph",
        "list_item",
        "table",
        "table_row",
        "kpi",
        "chart_series",
        "equation",
        "code",
        "caption",
        "footnote",
        "figure",
        "figure_description",
        "speaker_notes",
    }
)

LEGACY_TO_UNIFIED_TYPE: dict[str, str] = {
    "title": "heading",
    "slide_title": "heading",
    "worksheet": "heading",
    "sheet": "heading",
    "row": "table_row",
    "chart_reference": "chart_series",
    "chart": "chart_series",
    "image_reference": "figure",
    "diagram_reference": "figure",
    "diagram": "figure",
    "ocr_text": "paragraph",
}


def canonical_content_type(raw_type: str | None) -> str:
    """Map raw/legacy extractor content_type strings onto the M1 unified taxonomy."""
    key = (raw_type or "paragraph").strip().lower()
    if key in UNIFIED_CONTENT_TYPES:
        return key
    return LEGACY_TO_UNIFIED_TYPE.get(key, key or "paragraph")


@dataclass
class DroppedItem:
    reason: str
    content_type: str
    text_preview: str
    page_number: int | None = None
    slide_number: int | None = None
    sheet_name: str | None = None
    bbox: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        loc: str | None = None
        if self.page_number is not None:
            loc = f"Page {self.page_number}"
        elif self.slide_number is not None:
            loc = f"Slide {self.slide_number}"
        elif self.sheet_name:
            loc = f"Sheet {self.sheet_name}"
        return {
            "reason": self.reason,
            "content_type": self.content_type,
            "location": loc,
            "bbox": self.bbox,
            "text_preview": self.text_preview[:160],
        }


class ExtractedItemList(list):
    """List subclass preserving standard list semantics plus extraction diagnostics."""

    def __init__(
        self,
        items: Sequence["ExtractedItem"] = (),
        *,
        dropped_items: list[DroppedItem] | None = None,
        warnings: list[str] | None = None,
    ) -> None:
        super().__init__(items)
        self.dropped_items: list[DroppedItem] = list(dropped_items or [])
        self.warnings: list[str] = list(warnings or [])


@dataclass
class ExtractedItem:
    content_type: str
    content: dict[str, Any]
    source: dict[str, Any] = field(default_factory=dict)
    page_number: int | None = None
    slide_number: int | None = None
    sheet_name: str | None = None
    cell_reference: str | None = None
    content_order: int = 0


def item_preview(item: ExtractedItem, max_chars: int = 120) -> str:
    """Return a concise single-line preview for CLI / diagnostics."""
    content = item.content if isinstance(item.content, dict) else {}
    raw = (
        content.get("text")
        or content.get("description")
        or content.get("caption")
        or content.get("reference")
        or content.get("name")
    )
    if not raw and (isinstance(content.get("headers"), list) or isinstance(content.get("rows"), list)):
        headers = content.get("headers") or []
        rows = content.get("rows") or []
        raw = f"headers={headers[:5]} ({len(rows)} rows)"
    elif not raw and isinstance(content.get("cells"), list):
        raw = " | ".join(str(c.get("value", "")) for c in content["cells"][:6])
    s = " ".join(str(raw or "").split())
    if len(s) > max_chars:
        return s[: max_chars - 1] + "…"
    return s


def build_extraction_report(
    items: Sequence[ExtractedItem],
    *,
    file_type: str | None = None,
) -> dict[str, Any]:
    """Summarize counts by unified content type, dropped items, tables, figures, and warnings."""
    unified_counts: Counter[str] = Counter()
    raw_counts: Counter[str] = Counter()
    for it in items:
        raw_t = (it.content_type or "paragraph").lower()
        raw_counts[raw_t] += 1
        unified_counts[canonical_content_type(raw_t)] += 1

    dropped_items: list[DroppedItem] = list(getattr(items, "dropped_items", []) or [])
    warnings: list[str] = list(getattr(items, "warnings", []) or [])

    dropped_counts: Counter[str] = Counter()
    for d in dropped_items:
        dropped_counts[d.reason] += 1

    return {
        "file_type": (file_type or "").lower() or None,
        "total_items": len(items),
        "counts_by_type": dict(sorted(unified_counts.items())),
        "raw_counts_by_type": dict(sorted(raw_counts.items())),
        "tables_count": unified_counts.get("table", 0),
        "figures_count": (
            unified_counts.get("figure", 0) + unified_counts.get("figure_description", 0)
        ),
        "dropped_total": len(dropped_items),
        "dropped_counts": dict(sorted(dropped_counts.items())),
        "dropped_items_sample": [d.to_dict() for d in dropped_items[:50]],
        "warnings": warnings,
    }


def text_item(
    text: str,
    *,
    content_type: str = "paragraph",
    page_number: int | None = None,
    slide_number: int | None = None,
    sheet_name: str | None = None,
    cell_reference: str | None = None,
    source: dict[str, Any] | None = None,
) -> ExtractedItem | None:
    normalized_text = " ".join(text.split())
    if not normalized_text:
        return None
    return ExtractedItem(
        content_type=content_type,
        content={"text": normalized_text},
        source=source or {},
        page_number=page_number,
        slide_number=slide_number,
        sheet_name=sheet_name,
        cell_reference=cell_reference,
    )
