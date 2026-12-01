import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_MODEL_NAME: str = "BAAI/bge-reranker-base"
DEFAULT_TOP_N: int = 5
DEFAULT_MAX_CANDIDATES: int = 15
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_MAX_LENGTH: int = 512

_ENCODER_CACHE: dict[tuple[str, str | None, int | None], Any] = {}
_ENCODER_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class RerankResult:
    chunk_id: uuid.UUID
    rerank_score: float
    doc_id: uuid.UUID
    doc_version: int
    content_type: str
    page_start: int | None = None
    page_end: int | None = None
    section_path: str | None = None
    text: str | None = None
    element_ids: list[uuid.UUID] | None = None
    owner_id: uuid.UUID | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    ranks: dict[str, int] = field(default_factory=dict)
    dense_score: float | None = None
    sparse_score: float | None = None
    latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def score(self) -> float:
        """Alias for rerank_score to maintain consistency across retrieval models."""
        return self.rerank_score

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


@dataclass(frozen=True)
class RerankResponse(Sequence[RerankResult]):
    results: list[RerankResult]
    latency_ms: float
    model_name: str
    candidates_count: int

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, index: Any) -> Any:
        return self.results[index]

    def __iter__(self):
        return iter(self.results)


class _CrossEncoderProtocol(Protocol):
    def predict(
        self,
        sentences: Sequence[tuple[str, str]],
        *,
        batch_size: int = ...,
        show_progress_bar: bool = ...,
        convert_to_numpy: bool = ...,
    ) -> Any: ...


def _extract_field(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    if hasattr(item, key):
        val = getattr(item, key)
        return val if val is not None else default
    if hasattr(item, "metadata") and isinstance(item.metadata, dict):
        return item.metadata.get(key, default)
    return default


def _extract_chunk_text(item: Any) -> str:
    text = _extract_field(item, "text")
    if text and isinstance(text, str) and text.strip():
        return text.strip()

    embed_text = _extract_field(item, "embed_text")
    if embed_text and isinstance(embed_text, str) and embed_text.strip():
        return embed_text.strip()

    metadata = _extract_field(item, "metadata")
    if isinstance(metadata, dict):
        meta_text = metadata.get("text") or metadata.get("content")
        if meta_text and isinstance(meta_text, str) and meta_text.strip():
            return meta_text.strip()

    section = _extract_field(item, "section_path")
    if section and isinstance(section, str) and section.strip():
        return section.strip()

    return ""


class BGEReranker:
    """Cross-encoder reranker using BAAI/bge-reranker-base to score (query, chunk_text) pairs."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
        encoder: _CrossEncoderProtocol | Any | None = None,
        encoder_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("Reranker model name cannot be empty.")
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        if max_length < 1:
            raise ValueError("Max length must be positive.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._encoder = encoder
        self._encoder_factory = encoder_factory
        self.last_latency_ms: float | None = None

    def _get_encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder

        options: dict[str, Any] = {}
        if self.device is not None:
            options["device"] = self.device
        if self.max_length is not None:
            options["max_length"] = self.max_length

        if self._encoder_factory is not None:
            self._encoder = self._encoder_factory(self.model_name, **options)
            return self._encoder

        cache_key = (self.model_name, self.device, self.max_length)
        with _ENCODER_CACHE_LOCK:
            cached = _ENCODER_CACHE.get(cache_key)
            if cached is None:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as error:
                    raise RuntimeError(
                        "BGE reranking requires sentence-transformers. "
                        "Install the backend dependencies before loading the model."
                    ) from error
                cached = CrossEncoder(self.model_name, **options)
                _ENCODER_CACHE[cache_key] = cached
            self._encoder = cached
        return self._encoder

    def rerank(
        self,
        query: str,
        candidates: Sequence[Any] | None,
        *,
        top_n: int = DEFAULT_TOP_N,
        top_k: int | None = None,
        max_candidates: int | None = DEFAULT_MAX_CANDIDATES,
    ) -> RerankResponse:
        """Score each (query, chunk_text) pair with the cross-encoder and return reranked candidates.

        Preserves all candidate citation metadata and RRF provenance.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        effective_top = top_k if top_k is not None else top_n
        if effective_top < 1:
            raise ValueError("top_n must be positive.")

        if not candidates:
            return RerankResponse(
                results=[],
                latency_ms=0.0,
                model_name=self.model_name,
                candidates_count=0,
            )

        # Restrict candidate pool to top max_candidates to preserve CPU performance
        eval_candidates = (
            list(candidates[:max_candidates])
            if max_candidates is not None and max_candidates > 0
            else list(candidates)
        )
        if not eval_candidates:
            return RerankResponse(
                results=[],
                latency_ms=0.0,
                model_name=self.model_name,
                candidates_count=0,
            )

        clean_query = query.strip()
        pairs: list[tuple[str, str]] = []
        for cand in eval_candidates:
            chunk_text = _extract_chunk_text(cand)
            pairs.append((clean_query, chunk_text))

        start_time = time.perf_counter()
        encoder = self._get_encoder()

        try:
            scores = encoder.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except TypeError:
            # Fallback for simpler fake or custom encoders without batch_size/progress_bar kwargs
            scores = encoder.predict(pairs)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        self.last_latency_ms = round(elapsed_ms, 3)

        if hasattr(scores, "tolist"):
            score_list = scores.tolist()
        elif isinstance(scores, (list, tuple)):
            score_list = list(scores)
        else:
            score_list = [float(scores)]

        if len(score_list) != len(eval_candidates):
            raise ValueError(
                f"Reranker returned {len(score_list)} scores for {len(eval_candidates)} candidates."
            )

        scored_candidates: list[tuple[float, int, Any]] = []
        for orig_idx, (cand, raw_score) in enumerate(zip(eval_candidates, score_list, strict=True)):
            scored_candidates.append((float(raw_score), orig_idx + 1, cand))

        # Sort by rerank_score descending, tie-breaking by original rank
        scored_candidates.sort(key=lambda x: (-x[0], x[1]))

        results: list[RerankResult] = []
        for score, rrf_rank, cand in scored_candidates[:effective_top]:
            raw_chunk_id = _extract_field(cand, "chunk_id") or _extract_field(cand, "id")
            chunk_id = (
                uuid.UUID(str(raw_chunk_id))
                if not isinstance(raw_chunk_id, uuid.UUID) and raw_chunk_id
                else raw_chunk_id or uuid.uuid4()
            )

            raw_doc_id = _extract_field(cand, "doc_id")
            doc_id = (
                uuid.UUID(str(raw_doc_id))
                if not isinstance(raw_doc_id, uuid.UUID) and raw_doc_id
                else raw_doc_id or uuid.UUID(int=0)
            )

            raw_owner_id = _extract_field(cand, "owner_id")
            owner_id = (
                uuid.UUID(str(raw_owner_id))
                if not isinstance(raw_owner_id, uuid.UUID) and raw_owner_id
                else raw_owner_id
            )

            element_ids = _extract_field(cand, "element_ids")
            clean_element_ids = (
                [uuid.UUID(str(e)) if not isinstance(e, uuid.UUID) else e for e in element_ids]
                if element_ids
                else None
            )

            meta = _extract_field(cand, "metadata")
            meta_dict = dict(meta) if isinstance(meta, dict) else {}

            page_start = _extract_field(cand, "page_start")
            if page_start is None:
                page_start = _extract_field(cand, "page")

            # Extract RRF and component ranks
            rrf_score = _extract_field(cand, "score") if hasattr(cand, "score") else None
            if hasattr(cand, "rrf_score") and cand.rrf_score is not None:
                rrf_score = cand.rrf_score

            results.append(
                RerankResult(
                    chunk_id=chunk_id,
                    rerank_score=score,
                    doc_id=doc_id,
                    doc_version=int(_extract_field(cand, "doc_version", 1)),
                    content_type=str(_extract_field(cand, "content_type", "unknown")),
                    page_start=int(page_start) if page_start is not None else None,
                    page_end=int(_extract_field(cand, "page_end")) if _extract_field(cand, "page_end") is not None else None,
                    section_path=_extract_field(cand, "section_path"),
                    text=_extract_field(cand, "text"),
                    element_ids=clean_element_ids,
                    owner_id=owner_id,
                    rrf_score=float(rrf_score) if rrf_score is not None else None,
                    rrf_rank=_extract_field(cand, "rrf_rank", rrf_rank),
                    dense_rank=_extract_field(cand, "dense_rank"),
                    sparse_rank=_extract_field(cand, "sparse_rank"),
                    ranks=_extract_field(cand, "ranks", {}),
                    dense_score=_extract_field(cand, "dense_score"),
                    sparse_score=_extract_field(cand, "sparse_score"),
                    latency_ms=self.last_latency_ms,
                    metadata=meta_dict,
                )
            )

        return RerankResponse(
            results=results,
            latency_ms=self.last_latency_ms or 0.0,
            model_name=self.model_name,
            candidates_count=len(eval_candidates),
        )


def rerank_candidates(
    query: str,
    candidates: Sequence[Any] | None,
    *,
    reranker: BGEReranker | None = None,
    top_n: int = DEFAULT_TOP_N,
    top_k: int | None = None,
    max_candidates: int | None = DEFAULT_MAX_CANDIDATES,
) -> RerankResponse:
    """Convenience helper to rerank candidates with an optional or default BGEReranker instance."""
    if reranker is None:
        reranker = BGEReranker()
    return reranker.rerank(
        query,
        candidates,
        top_n=top_n,
        top_k=top_k,
        max_candidates=max_candidates,
    )


# Alias
rerank = rerank_candidates
