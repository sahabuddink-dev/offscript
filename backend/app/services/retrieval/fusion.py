import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_RRF_K: int = 60
DEFAULT_TOP_K: int = 20


@dataclass(frozen=True)
class FusedSearchResult:
    chunk_id: uuid.UUID
    score: float
    doc_id: uuid.UUID
    doc_version: int
    content_type: str
    page_start: int | None = None
    page_end: int | None = None
    section_path: str | None = None
    text: str | None = None
    element_ids: list[uuid.UUID] | None = None
    owner_id: uuid.UUID | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    ranks: dict[str, int] = field(default_factory=dict)
    dense_score: float | None = None
    sparse_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page(self) -> int | None:
        return self.page_start

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.metadata:
            return self.metadata[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


class _CandidateData:
    def __init__(self, chunk_id: uuid.UUID) -> None:
        self.chunk_id = chunk_id
        self.score: float = 0.0
        self.doc_id: uuid.UUID | None = None
        self.doc_version: int = 1
        self.content_type: str = "unknown"
        self.page_start: int | None = None
        self.page_end: int | None = None
        self.section_path: str | None = None
        self.text: str | None = None
        self.element_ids: list[uuid.UUID] | None = None
        self.owner_id: uuid.UUID | None = None
        self.dense_rank: int | None = None
        self.sparse_rank: int | None = None
        self.ranks: dict[str, int] = {}
        self.dense_score: float | None = None
        self.sparse_score: float | None = None
        self.metadata: dict[str, Any] = {}


def _extract_field(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    if hasattr(item, key):
        val = getattr(item, key)
        return val if val is not None else default
    if hasattr(item, "metadata") and isinstance(item.metadata, dict):
        return item.metadata.get(key, default)
    return default


def reciprocal_rank_fusion(
    dense_results: Sequence[Any] | None = None,
    sparse_results: Sequence[Any] | None = None,
    k: int = DEFAULT_RRF_K,
    top_k: int = DEFAULT_TOP_K,
    *,
    ranked_lists: Sequence[tuple[str, Sequence[Any]]] | Sequence[Sequence[Any]] | None = None,
) -> list[FusedSearchResult]:
    """Combine ranked retrieval results using Reciprocal Rank Fusion (RRF).

    Formula: score = sum(1.0 / (k + rank)) for each ranking system where rank is 1-indexed.
    Raw similarity or lexical scores are NOT used for fusion; only ranking positions determine the score.
    Duplicates are merged by chunk_id, and citation metadata is preserved.
    """
    if k < 1:
        raise ValueError("RRF parameter k must be positive.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    # Prepare list of (system_name, items) to fuse
    lists_to_fuse: list[tuple[str, Sequence[Any]]] = []

    if ranked_lists is not None:
        for idx, entry in enumerate(ranked_lists):
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
                name, items = entry
                if items:
                    lists_to_fuse.append((name, items))
            elif isinstance(entry, Sequence):
                if entry:
                    lists_to_fuse.append((f"list_{idx + 1}", entry))
    elif (
        dense_results is not None
        and sparse_results is None
        and isinstance(dense_results, Sequence)
        and len(dense_results) > 0
        and isinstance(dense_results[0], Sequence)
        and not hasattr(dense_results[0], "chunk_id")
        and not isinstance(dense_results[0], dict)
    ):
        # Support passing a sequence of lists: reciprocal_rank_fusion([dense, sparse])
        for idx, sublist in enumerate(dense_results):
            if sublist:
                lists_to_fuse.append((f"list_{idx + 1}", sublist))
    else:
        if dense_results:
            lists_to_fuse.append(("dense", dense_results))
        if sparse_results:
            lists_to_fuse.append(("sparse", sparse_results))

    if not lists_to_fuse:
        return []

    candidates: dict[uuid.UUID, _CandidateData] = {}

    for system_name, items in lists_to_fuse:
        seen_in_current_list: set[uuid.UUID] = set()
        for pos, item in enumerate(items):
            raw_chunk_id = _extract_field(item, "chunk_id")
            if raw_chunk_id is None:
                raw_chunk_id = _extract_field(item, "id")
            if raw_chunk_id is None:
                continue

            chunk_id = (
                uuid.UUID(str(raw_chunk_id))
                if not isinstance(raw_chunk_id, uuid.UUID)
                else raw_chunk_id
            )

            # Prevent double-counting if a chunk appears multiple times within the same list
            if chunk_id in seen_in_current_list:
                continue
            seen_in_current_list.add(chunk_id)

            if chunk_id not in candidates:
                candidates[chunk_id] = _CandidateData(chunk_id)

            candidate = candidates[chunk_id]
            # 1-indexed rank
            rank = pos + 1
            candidate.score += 1.0 / (k + rank)
            candidate.ranks[system_name] = rank

            if system_name == "dense":
                candidate.dense_rank = rank
                raw_score = _extract_field(item, "score")
                if raw_score is not None and candidate.dense_score is None:
                    candidate.dense_score = float(raw_score)
            elif system_name == "sparse":
                candidate.sparse_rank = rank
                raw_score = _extract_field(item, "score")
                if raw_score is not None and candidate.sparse_score is None:
                    candidate.sparse_score = float(raw_score)

            # Preserve metadata
            raw_doc_id = _extract_field(item, "doc_id")
            if raw_doc_id is not None and candidate.doc_id is None:
                candidate.doc_id = (
                    uuid.UUID(str(raw_doc_id))
                    if not isinstance(raw_doc_id, uuid.UUID)
                    else raw_doc_id
                )

            raw_doc_version = _extract_field(item, "doc_version")
            if raw_doc_version is not None:
                candidate.doc_version = int(raw_doc_version)

            raw_content_type = _extract_field(item, "content_type")
            if raw_content_type and candidate.content_type == "unknown":
                candidate.content_type = str(raw_content_type)

            page_start = _extract_field(item, "page_start")
            if page_start is None:
                page_start = _extract_field(item, "page")
            if page_start is not None and candidate.page_start is None:
                candidate.page_start = int(page_start)

            page_end = _extract_field(item, "page_end")
            if page_end is not None and candidate.page_end is None:
                candidate.page_end = int(page_end)

            section_path = _extract_field(item, "section_path")
            if section_path and candidate.section_path is None:
                candidate.section_path = str(section_path)

            text = _extract_field(item, "text")
            if text and candidate.text is None:
                candidate.text = str(text)

            element_ids = _extract_field(item, "element_ids")
            if element_ids is not None and candidate.element_ids is None:
                candidate.element_ids = [
                    uuid.UUID(str(eid)) if not isinstance(eid, uuid.UUID) else eid
                    for eid in element_ids
                ]

            owner_id = _extract_field(item, "owner_id")
            if owner_id is not None and candidate.owner_id is None:
                candidate.owner_id = (
                    uuid.UUID(str(owner_id))
                    if not isinstance(owner_id, uuid.UUID)
                    else owner_id
                )

            meta = _extract_field(item, "metadata")
            if isinstance(meta, dict):
                candidate.metadata.update(meta)

    # Sort candidates by RRF score descending, tie-breaking by best rank and chunk ID string
    sorted_candidates = sorted(
        candidates.values(),
        key=lambda c: (-c.score, min(c.ranks.values()) if c.ranks else 999999, str(c.chunk_id)),
    )

    fused_results: list[FusedSearchResult] = []
    for cand in sorted_candidates[:top_k]:
        fused_results.append(
            FusedSearchResult(
                chunk_id=cand.chunk_id,
                score=cand.score,
                doc_id=cand.doc_id or uuid.UUID(int=0),
                doc_version=cand.doc_version,
                content_type=cand.content_type,
                page_start=cand.page_start,
                page_end=cand.page_end,
                section_path=cand.section_path,
                text=cand.text,
                element_ids=cand.element_ids,
                owner_id=cand.owner_id,
                dense_rank=cand.dense_rank,
                sparse_rank=cand.sparse_rank,
                ranks=cand.ranks,
                dense_score=cand.dense_score,
                sparse_score=cand.sparse_score,
                metadata=cand.metadata,
            )
        )

    return fused_results


# Alias
fuse_rrf = reciprocal_rank_fusion
