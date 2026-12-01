"""Structure-preserving TXT, Markdown (.md), and CSV (.csv) extractor (M3)."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from app.services.document_processing.base import (
    ExtractedItem,
    ExtractedItemList,
    ProcessingError,
)
from app.services.document_processing.cleaner import clean_extracted_text

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_LIST_RE = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)(.+)$")
_MD_PIPE_SEP_RE = re.compile(r"^\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?$")


def _read_text_auto_encoding(file_path: Path) -> tuple[str, str]:
    raw = file_path.read_bytes()
    if not raw:
        return "", "utf-8"
    for enc in ("utf-8-sig", "utf-16", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise ProcessingError("The text document encoding could not be decoded.")


def _parse_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [clean_extracted_text(cell.strip()) for cell in stripped.split("|")]


def _extract_csv_text(text: str, *, encoding: str) -> ExtractedItemList:
    items: ExtractedItemList = ExtractedItemList()
    if not text.strip():
        return items
    rows = [
        [clean_extracted_text(c.strip()) for c in row]
        for row in csv.reader(io.StringIO(text))
        if any(c.strip() for c in row)
    ]
    if not rows:
        return items
    headers = rows[0]
    data_rows = rows[1:]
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

    items.append(
        ExtractedItem(
            content_type="table",
            content={
                "headers": headers,
                "rows": data_rows,
                "linearized_rows": linearized_rows,
                "row_count": len(rows),
                "column_count": max(map(len, rows), default=0),
            },
            source={"parser": f"csv ({encoding})"},
        )
    )
    for r_idx, (d_row, lin) in enumerate(zip(data_rows, linearized_rows), start=1):
        items.append(
            ExtractedItem(
                content_type="table_row",
                content={"text": lin, "row_index": r_idx, "headers": headers, "cells": d_row},
                source={"parser": f"csv ({encoding})", "row_number": r_idx + 1},
            )
        )
    return items


def extract_txt(file_path: Path) -> ExtractedItemList:
    try:
        text, encoding = _read_text_auto_encoding(file_path)
    except ProcessingError:
        raise
    except OSError as error:
        raise ProcessingError("The text document could not be read.") from error

    ext = file_path.suffix.lower()
    if ext == ".csv":
        return _extract_csv_text(text, encoding=encoding)

    items: ExtractedItemList = ExtractedItemList()
    lines = text.splitlines()
    n = len(lines)
    i = 0
    in_code = False
    code_buf: list[str] = []
    code_start = 1

    while i < n:
        raw_line = lines[i]
        stripped = raw_line.strip()

        # Fenced code blocks
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
                code_start = i + 1
            else:
                in_code = False
                code_txt = "\n".join(code_buf).strip("\n")
                if code_txt:
                    items.append(
                        ExtractedItem(
                            content_type="code",
                            content={"text": code_txt},
                            source={"parser": encoding, "line_number": code_start},
                        )
                    )
            i += 1
            continue

        if in_code:
            code_buf.append(raw_line)
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        # Markdown pipe table detection: header line + separator line + body rows
        if (
            "|" in stripped
            and i + 1 < n
            and _MD_PIPE_SEP_RE.match(lines[i + 1].strip())
        ):
            headers = _parse_pipe_row(stripped)
            j = i + 2
            data_rows: list[list[str]] = []
            while j < n and "|" in lines[j] and lines[j].strip():
                data_rows.append(_parse_pipe_row(lines[j]))
                j += 1
            lin_rows: list[str] = []
            for r in data_rows:
                pairs = [
                    f"{headers[idx] if idx < len(headers) and headers[idx] else f'Column {idx + 1}'}: {val}"
                    for idx, val in enumerate(r)
                    if val
                ]
                if pairs:
                    lin_rows.append(" | ".join(pairs))
            items.append(
                ExtractedItem(
                    content_type="table",
                    content={
                        "headers": headers,
                        "rows": data_rows,
                        "linearized_rows": lin_rows,
                        "row_count": 1 + len(data_rows),
                        "column_count": max([len(headers)] + [len(r) for r in data_rows], default=0),
                    },
                    source={"parser": encoding, "line_number": i + 1, "layout": "markdown_table"},
                )
            )
            for r_idx, (r_cells, lin) in enumerate(zip(data_rows, lin_rows), start=1):
                items.append(
                    ExtractedItem(
                        content_type="table_row",
                        content={"text": lin, "row_index": r_idx, "headers": headers, "cells": r_cells},
                        source={"parser": encoding, "line_number": i + 2 + r_idx},
                    )
                )
            i = j
            continue

        # Markdown headings (# ... ######)
        hm = _MD_HEADING_RE.match(stripped)
        if hm:
            lvl = min(len(hm.group(1)), 4)
            htxt = clean_extracted_text(hm.group(2))
            if htxt:
                items.append(
                    ExtractedItem(
                        content_type="heading",
                        content={"text": htxt, "heading_level": lvl},
                        source={"parser": encoding, "line_number": i + 1},
                    )
                )
            i += 1
            continue

        # Markdown / plain lists
        lm = _MD_LIST_RE.match(stripped)
        if lm and ext in (".md", ".markdown"):
            ltxt = clean_extracted_text(stripped)
            if ltxt:
                items.append(
                    ExtractedItem(
                        content_type="list_item",
                        content={"text": ltxt},
                        source={"parser": encoding, "line_number": i + 1},
                    )
                )
            i += 1
            continue

        cleaned = clean_extracted_text(stripped)
        if cleaned:
            items.append(
                ExtractedItem(
                    content_type="paragraph",
                    content={"text": cleaned},
                    source={"parser": encoding, "line_number": i + 1},
                )
            )
        i += 1

    return items
