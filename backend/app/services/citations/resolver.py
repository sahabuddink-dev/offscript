"""Citation reference parser and resolver."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ResolvedCitation:
    citation_index: int
    doc_id: uuid.UUID
    document_filename: str
    chunk_id: uuid.UUID | None = None
    page_start: int | None = None
    page_end: int | None = None
    section_path: str = "root"
    content_type: str = "paragraph"
    evidence_snippet: str = ""
    element_ids: list[uuid.UUID] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_index": self.citation_index,
            "index": self.citation_index,
            "doc_id": str(self.doc_id),
            "document_filename": self.document_filename,
            "chunk_id": str(self.chunk_id) if self.chunk_id else None,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section_path": self.section_path,
            "content_type": self.content_type,
            "evidence_snippet": self.evidence_snippet,
            "snippet": self.evidence_snippet,
            "element_ids": [str(e) for e in self.element_ids],
        }


def parse_citation_indices(text: str) -> list[int]:
    """Parse all unique [S1], [S2], [S1, S2] source marker numbers in text.

    Ignores plain bracketed number arrays like [80, 75, 90].
    """
    indices: set[int] = set()
    matches = re.findall(r"\[S(\d+(?:\s*,\s*S?\d+)*)\]", text)
    for m in matches:
        for part in m.split(","):
            part_clean = part.strip().lstrip("S")
            if part_clean.isdigit():
                indices.add(int(part_clean))
    return sorted(list(indices))


def resolve_citations(
    cited_indices: list[int],
    retrieved_sources: list[dict[str, Any]],
) -> list[ResolvedCitation]:
    """Resolve 1-based citation indices to authoritative retrieved source chunks."""
    resolved: list[ResolvedCitation] = []

    for idx in cited_indices:
        # Indices are 1-based: [1] -> retrieved_sources[0]
        array_pos = idx - 1
        if 0 <= array_pos < len(retrieved_sources):
            src = retrieved_sources[array_pos]
            raw_doc_id = src.get("doc_id")
            doc_id = (
                raw_doc_id
                if isinstance(raw_doc_id, uuid.UUID)
                else uuid.UUID(str(raw_doc_id))
            )

            raw_chunk_id = src.get("chunk_id")
            chunk_id = (
                raw_chunk_id
                if isinstance(raw_chunk_id, uuid.UUID) or raw_chunk_id is None
                else uuid.UUID(str(raw_chunk_id))
            )

            text = src.get("text", "")
            snippet = text[:220].strip() + ("…" if len(text) > 220 else "")

            raw_elements = src.get("element_ids") or []
            element_ids = [
                e if isinstance(e, uuid.UUID) else uuid.UUID(str(e))
                for e in raw_elements
                if e
            ]

            resolved.append(
                ResolvedCitation(
                    citation_index=idx,
                    doc_id=doc_id,
                    document_filename=src.get("document_filename") or "Document",
                    chunk_id=chunk_id,
                    page_start=src.get("page_start") or src.get("page"),
                    page_end=src.get("page_end"),
                    section_path=src.get("section_path") or "root",
                    content_type=src.get("content_type") or "paragraph",
                    evidence_snippet=snippet,
                    element_ids=element_ids,
                )
            )

    return resolved
