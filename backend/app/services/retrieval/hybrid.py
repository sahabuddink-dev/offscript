import logging
import os
import threading
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import MIN_RERANK_SCORE, RERANK_MAX_CANDIDATES
from app.models import Chunk, Document
from app.services.embeddings import BGEEmbedder
from app.services.reranking import BGEReranker, RerankResponse, RerankResult
from app.services.retrieval.fusion import FusedSearchResult, reciprocal_rank_fusion
from app.services.retrieval.sparse import SparseSearchResult, search_chunks_sparse
from app.services.vector_index import ChromaVectorIndex, DenseSearchResult

logger = logging.getLogger(__name__)

DEFAULT_DENSE_LIMIT: int = 30
DEFAULT_SPARSE_LIMIT: int = 30
DEFAULT_FUSION_TOP_K: int = 20
DEFAULT_FINAL_TOP_K: int = 5
DEFAULT_RRF_K: int = 60
DEFAULT_MAX_RERANK_CANDIDATES: int = RERANK_MAX_CANDIDATES
DEFAULT_MIN_RERANK_SCORE: float = MIN_RERANK_SCORE


@dataclass(frozen=True)
class HybridStageLatencies:
    embed_ms: float = 0.0
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    db_fetch_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "embed_ms": self.embed_ms,
            "dense_ms": self.dense_ms,
            "sparse_ms": self.sparse_ms,
            "fusion_ms": self.fusion_ms,
            "rerank_ms": self.rerank_ms,
            "db_fetch_ms": self.db_fetch_ms,
            "total_ms": self.total_ms,
        }


@dataclass(frozen=True)
class HybridSearchResult:
    chunk_id: uuid.UUID
    score: float
    doc_id: uuid.UUID
    doc_version: int
    content_type: str
    text: str
    page_start: int | None = None
    page_end: int | None = None
    section_path: str = "root"
    element_ids: list[uuid.UUID] | None = None
    owner_id: uuid.UUID | None = None
    token_count: int = 0
    strategy: str = "structure_aware"
    rerank_score: float | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    document_filename: str | None = None
    parent_chunk_id: uuid.UUID | None = None
    parent_text: str | None = None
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


@dataclass(frozen=True)
class HybridRetrievalResponse(Sequence[HybridSearchResult]):
    results: list[HybridSearchResult]
    query: str
    total_candidates: int
    latencies: HybridStageLatencies

    @property
    def latency_ms(self) -> float:
        return self.latencies.total_ms

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, index: Any) -> Any:
        return self.results[index]

    def __iter__(self):
        return iter(self.results)


class HybridRetriever:
    """Orchestrates end-to-end hybrid retrieval:

    1. Validates query and authorized document scope (fails closed on empty scope).
    2. Generates query embeddings with BGEEmbedder.
    3. Runs dense ChromaDB retrieval and sparse PostgreSQL FTS retrieval concurrently.
    4. Combines results using Reciprocal Rank Fusion (RRF).
    5. Reranks candidates using BGEReranker.
    6. Fetches authoritative chunk text directly from PostgreSQL (never trusting ChromaDB for text).
    7. Performs a final permission-scope check to guarantee no unauthorized data leaks.
    """

    def __init__(
        self,
        *,
        embedder: BGEEmbedder | Any | None = None,
        vector_index: ChromaVectorIndex | Any | None = None,
        reranker: BGEReranker | Any | None = None,
        dense_limit: int = DEFAULT_DENSE_LIMIT,
        sparse_limit: int = DEFAULT_SPARSE_LIMIT,
        fusion_top_k: int = DEFAULT_FUSION_TOP_K,
        final_top_k: int = DEFAULT_FINAL_TOP_K,
        rrf_k: int = DEFAULT_RRF_K,
        max_rerank_candidates: int = DEFAULT_MAX_RERANK_CANDIDATES,
        min_rerank_score: float = DEFAULT_MIN_RERANK_SCORE,
    ) -> None:
        if dense_limit < 1:
            raise ValueError("dense_limit must be positive.")
        if sparse_limit < 1:
            raise ValueError("sparse_limit must be positive.")
        if fusion_top_k < 1:
            raise ValueError("fusion_top_k must be positive.")
        if final_top_k < 1:
            raise ValueError("final_top_k must be positive.")
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive.")

        self.embedder = embedder or BGEEmbedder()
        self.vector_index = vector_index or ChromaVectorIndex(embedder=self.embedder)
        self.reranker = reranker or BGEReranker()
        self.dense_limit = dense_limit
        self.sparse_limit = sparse_limit
        self.fusion_top_k = fusion_top_k
        self.final_top_k = final_top_k
        self.rrf_k = rrf_k
        self.max_rerank_candidates = max_rerank_candidates
        self.min_rerank_score = min_rerank_score

    def retrieve(
        self,
        db: Session,
        query: str,
        *,
        allowed_document_ids: Sequence[uuid.UUID | str],
        extra_queries: Sequence[str] | None = None,
        rerank_query: str | None = None,
        top_k: int | None = None,
        dense_limit: int | None = None,
        sparse_limit: int | None = None,
        fusion_top_k: int | None = None,
        max_rerank_candidates: int | None = None,
        min_rerank_score: float | None = None,
        dynamic_top_k: bool = True,
    ) -> HybridRetrievalResponse:
        total_start = time.perf_counter()

        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        clean_query = query.strip()
        effective_final_top_k = top_k if top_k is not None else self.final_top_k
        if effective_final_top_k < 1:
            raise ValueError("top_k must be positive.")

        effective_dense_limit = dense_limit if dense_limit is not None else self.dense_limit
        effective_sparse_limit = sparse_limit if sparse_limit is not None else self.sparse_limit
        effective_fusion_top_k = fusion_top_k if fusion_top_k is not None else self.fusion_top_k
        effective_max_rerank = (
            max_rerank_candidates if max_rerank_candidates is not None else self.max_rerank_candidates
        )

        # 1. Permission check: fail closed if allowed_document_ids is empty
        if not allowed_document_ids:
            return HybridRetrievalResponse(
                results=[],
                query=clean_query,
                total_candidates=0,
                latencies=HybridStageLatencies(total_ms=0.0),
            )

        clean_doc_ids: set[uuid.UUID] = set()
        for did in allowed_document_ids:
            if did is not None and str(did).strip():
                clean_doc_ids.add(uuid.UUID(str(did)) if not isinstance(did, uuid.UUID) else did)

        if not clean_doc_ids:
            return HybridRetrievalResponse(
                results=[],
                query=clean_query,
                total_candidates=0,
                latencies=HybridStageLatencies(total_ms=0.0),
            )

        doc_ids_list = list(clean_doc_ids)

        # Normalize unique retrieval queries (original + optional rewritten queries)
        unique_queries: list[str] = [clean_query]
        if extra_queries:
            for eq in extra_queries:
                if isinstance(eq, str) and eq.strip() and eq.strip().lower() not in {
                    q.lower() for q in unique_queries
                }:
                    unique_queries.append(eq.strip())

        def _retrieve_for_query(q_str: str) -> tuple[list[DenseSearchResult], list[SparseSearchResult], float, float, float]:
            q_embed_ms = 0.0
            q_vec: list[float] | None = None
            try:
                t_emb = time.perf_counter()
                emb_res = self.embedder.embed_query(q_str)
                q_vec = (
                    emb_res.vector
                    if hasattr(emb_res, "vector")
                    else list(emb_res)
                )
                q_embed_ms = round((time.perf_counter() - t_emb) * 1000.0, 3)
            except Exception as error:
                logger.warning("Query embedding generation failed: %s", error)

            def _run_d() -> tuple[list[DenseSearchResult], float]:
                if not q_vec:
                    return [], 0.0
                t_d = time.perf_counter()
                try:
                    res = self.vector_index.query_similarity(
                        query_vector=q_vec,
                        top_k=effective_dense_limit,
                        allowed_document_ids=doc_ids_list,
                    )
                    return res, round((time.perf_counter() - t_d) * 1000.0, 3)
                except Exception as e:
                    logger.warning("Dense retrieval failed or unavailable: %s", e)
                    return [], round((time.perf_counter() - t_d) * 1000.0, 3)

            def _run_s() -> tuple[list[SparseSearchResult], float]:
                t_s = time.perf_counter()
                try:
                    res = search_chunks_sparse(
                        db,
                        query=q_str,
                        allowed_document_ids=doc_ids_list,
                        limit=effective_sparse_limit,
                    )
                    return res, round((time.perf_counter() - t_s) * 1000.0, 3)
                except Exception as e:
                    logger.warning("Sparse retrieval failed or unavailable: %s", e)
                    return [], round((time.perf_counter() - t_s) * 1000.0, 3)

            with ThreadPoolExecutor(max_workers=2) as executor:
                f_d = executor.submit(_run_d)
                f_s = executor.submit(_run_s)
                d_res, d_ms = f_d.result()
                s_res, s_ms = f_s.result()
            return d_res, s_res, q_embed_ms, d_ms, s_ms

        embed_ms = 0.0
        dense_ms = 0.0
        sparse_ms = 0.0
        all_dense_for_single: list[DenseSearchResult] = []
        all_sparse_for_single: list[SparseSearchResult] = []
        multi_ranked_lists: list[tuple[str, Sequence[Any]]] = []
        total_candidates_found = 0

        for q_idx, q_str in enumerate(unique_queries):
            d_res, s_res, q_e_ms, q_d_ms, q_s_ms = _retrieve_for_query(q_str)
            embed_ms = round(embed_ms + q_e_ms, 3)
            dense_ms = round(dense_ms + q_d_ms, 3)
            sparse_ms = round(sparse_ms + q_s_ms, 3)
            total_candidates_found += len(d_res) + len(s_res)
            if len(unique_queries) == 1:
                all_dense_for_single = d_res
                all_sparse_for_single = s_res
            else:
                if d_res:
                    multi_ranked_lists.append((f"dense_q{q_idx}", d_res))
                if s_res:
                    multi_ranked_lists.append((f"sparse_q{q_idx}", s_res))

        # 5. RRF Fusion
        t_fusion = time.perf_counter()
        if len(unique_queries) == 1:
            fused_candidates: list[FusedSearchResult] = reciprocal_rank_fusion(
                all_dense_for_single,
                all_sparse_for_single,
                k=self.rrf_k,
                top_k=effective_fusion_top_k,
            )
        else:
            fused_candidates = reciprocal_rank_fusion(
                ranked_lists=multi_ranked_lists,
                k=self.rrf_k,
                top_k=effective_fusion_top_k,
            )
        fusion_ms = round((time.perf_counter() - t_fusion) * 1000.0, 3)

        if not fused_candidates:
            total_elapsed = round((time.perf_counter() - total_start) * 1000.0, 3)
            return HybridRetrievalResponse(
                results=[],
                query=clean_query,
                total_candidates=total_candidates_found,
                latencies=HybridStageLatencies(
                    embed_ms=embed_ms,
                    dense_ms=dense_ms,
                    sparse_ms=sparse_ms,
                    fusion_ms=fusion_ms,
                    total_ms=total_elapsed,
                ),
            )

        # 6. Authoritative chunk fetch from PostgreSQL + Permission Check BEFORE reranking
        #    so the Cross-Encoder always scores real PostgreSQL text, not empty Chroma text.
        t_db = time.perf_counter()
        pre_rerank_candidates = fused_candidates[:effective_max_rerank]
        candidate_ids = [r.chunk_id for r in pre_rerank_candidates]

        chunk_rows = db.execute(
            select(Chunk, Document.filename, Document.status)
            .join(Document, Document.id == Chunk.doc_id)
            .where(
                Chunk.id.in_(candidate_ids),
                Chunk.doc_id.in_(doc_ids_list),
                Document.status != "deleted",
            )
        ).all()
        db_fetch_ms = round((time.perf_counter() - t_db) * 1000.0, 3)

        chunk_map: dict[uuid.UUID, tuple[Chunk, str]] = {}
        parent_ids: set[uuid.UUID] = set()
        for chunk, doc_filename, doc_status in chunk_rows:
            if chunk.doc_id in clean_doc_ids and doc_status != "deleted":
                chunk_map[chunk.id] = (chunk, doc_filename)
                if getattr(chunk, "parent_chunk_id", None):
                    parent_ids.add(chunk.parent_chunk_id)

        if not chunk_map:
            total_elapsed = round((time.perf_counter() - total_start) * 1000.0, 3)
            return HybridRetrievalResponse(
                results=[],
                query=clean_query,
                total_candidates=total_candidates_found,
                latencies=HybridStageLatencies(
                    embed_ms=embed_ms,
                    dense_ms=dense_ms,
                    sparse_ms=sparse_ms,
                    fusion_ms=fusion_ms,
                    db_fetch_ms=db_fetch_ms,
                    total_ms=total_elapsed,
                ),
            )

        def _rerank_text(db_chunk: Chunk) -> str:
            sec = (db_chunk.section_path or "").strip()
            if sec and sec != "root":
                return f"[{sec}]\n{db_chunk.text}"
            return db_chunk.text

        hydrated_candidates = [
            replace(c, text=_rerank_text(chunk_map[c.chunk_id][0]))
            for c in pre_rerank_candidates
            if c.chunk_id in chunk_map
        ]

        # 7. Cross-Encoder Reranking on section-enriched authoritative PostgreSQL text
        effective_rerank_query = (rerank_query or "").strip() or (
            unique_queries[-1] if len(unique_queries) > 1 else clean_query
        )
        t_rerank = time.perf_counter()
        rerank_ms = 0.0
        reranker_succeeded = False
        try:
            rerank_response = self.reranker.rerank(
                effective_rerank_query,
                hydrated_candidates,
                top_n=effective_final_top_k,
                max_candidates=effective_max_rerank,
            )
            rerank_candidates_list = list(rerank_response.results)
            rerank_ms = rerank_response.latency_ms or round((time.perf_counter() - t_rerank) * 1000.0, 3)
            reranker_succeeded = True
        except Exception as error:
            logger.warning("Cross-encoder reranking failed, falling back to RRF candidates: %s", error)
            rerank_candidates_list = hydrated_candidates[:effective_final_top_k]
            rerank_ms = round((time.perf_counter() - t_rerank) * 1000.0, 3)

        effective_min_score = (
            min_rerank_score if min_rerank_score is not None else self.min_rerank_score
        )
        if reranker_succeeded and effective_min_score > 0.0:
            filtered: list[Any] = []
            for cand in rerank_candidates_list:
                r_score = getattr(cand, "rerank_score", None)
                if r_score is not None and float(r_score) < effective_min_score:
                    continue
                if (
                    dynamic_top_k
                    and len(filtered) >= 2
                    and r_score is not None
                    and float(getattr(filtered[0], "rerank_score", 0.0) or 0.0) >= 0.25
                    and float(r_score) < 0.08
                ):
                    break
                filtered.append(cand)
            rerank_candidates_list = filtered

        if not rerank_candidates_list:
            total_elapsed = round((time.perf_counter() - total_start) * 1000.0, 3)
            return HybridRetrievalResponse(
                results=[],
                query=clean_query,
                total_candidates=total_candidates_found,
                latencies=HybridStageLatencies(
                    embed_ms=embed_ms,
                    dense_ms=dense_ms,
                    sparse_ms=sparse_ms,
                    fusion_ms=fusion_ms,
                    rerank_ms=rerank_ms,
                    db_fetch_ms=db_fetch_ms,
                    total_ms=total_elapsed,
                ),
            )

        parent_text_map: dict[uuid.UUID, str] = {}
        if parent_ids:
            parent_rows = db.scalars(
                select(Chunk).where(Chunk.id.in_(list(parent_ids)))
            ).all()
            for p_chunk in parent_rows:
                parent_text_map[p_chunk.id] = p_chunk.text

        final_results: list[HybridSearchResult] = []
        for cand in rerank_candidates_list:
            if cand.chunk_id not in chunk_map:
                # Exclude if chunk is missing from DB, document was deleted, or doc_id is unauthorized
                continue

            chunk, doc_filename = chunk_map[cand.chunk_id]

            # Collect metadata
            meta = dict(cand.metadata) if hasattr(cand, "metadata") and isinstance(cand.metadata, dict) else {}
            if doc_filename:
                meta["document_filename"] = doc_filename
            meta["token_count"] = chunk.token_count
            meta["strategy"] = chunk.strategy

            rerank_score = (
                cand.rerank_score
                if hasattr(cand, "rerank_score") and cand.rerank_score is not None
                else getattr(cand, "score", 0.0)
            )

            final_results.append(
                HybridSearchResult(
                    chunk_id=chunk.id,
                    score=float(rerank_score),
                    doc_id=chunk.doc_id,
                    doc_version=chunk.doc_version,
                    content_type=chunk.content_type,
                    text=chunk.text,  # Pure authoritative PostgreSQL text
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section_path=chunk.section_path,
                    element_ids=chunk.element_ids,
                    owner_id=chunk.owner_id,
                    token_count=chunk.token_count,
                    strategy=chunk.strategy,
                    rerank_score=cand.rerank_score if hasattr(cand, "rerank_score") else None,
                    rrf_score=cand.rrf_score if hasattr(cand, "rrf_score") else getattr(cand, "score", None),
                    rrf_rank=cand.rrf_rank if hasattr(cand, "rrf_rank") else None,
                    dense_rank=cand.dense_rank if hasattr(cand, "dense_rank") else None,
                    sparse_rank=cand.sparse_rank if hasattr(cand, "sparse_rank") else None,
                    dense_score=cand.dense_score if hasattr(cand, "dense_score") else None,
                    sparse_score=cand.sparse_score if hasattr(cand, "sparse_score") else None,
                    document_filename=doc_filename,
                    parent_chunk_id=getattr(chunk, "parent_chunk_id", None),
                    parent_text=parent_text_map.get(getattr(chunk, "parent_chunk_id", None))
                    if getattr(chunk, "parent_chunk_id", None)
                    else None,
                    metadata=meta,
                )
            )

        total_elapsed = round((time.perf_counter() - total_start) * 1000.0, 3)
        return HybridRetrievalResponse(
            results=final_results,
            query=clean_query,
            total_candidates=total_candidates_found,
            latencies=HybridStageLatencies(
                embed_ms=embed_ms,
                dense_ms=dense_ms,
                sparse_ms=sparse_ms,
                fusion_ms=fusion_ms,
                rerank_ms=rerank_ms,
                db_fetch_ms=db_fetch_ms,
                total_ms=total_elapsed,
            ),
        )


_retriever: HybridRetriever | None = None
_retriever_lock = threading.Lock()


def get_retriever() -> HybridRetriever:
    """Return the shared process-wide HybridRetriever instance."""
    global _retriever
    with _retriever_lock:
        if _retriever is None:
            _retriever = HybridRetriever()
        return _retriever


def search_hybrid(
    db: Session,
    query: str,
    *,
    allowed_document_ids: Sequence[uuid.UUID | str],
    retriever: HybridRetriever | None = None,
    top_k: int | None = None,
    dense_limit: int | None = None,
    sparse_limit: int | None = None,
    fusion_top_k: int | None = None,
) -> HybridRetrievalResponse:
    """Convenience functional interface for hybrid retrieval."""
    if retriever is None:
        retriever = get_retriever()
    return retriever.retrieve(
        db,
        query,
        allowed_document_ids=allowed_document_ids,
        top_k=top_k,
        dense_limit=dense_limit,
        sparse_limit=sparse_limit,
        fusion_top_k=fusion_top_k,
    )


# Aliases
hybrid_retrieve = search_hybrid
hybrid_search = search_hybrid
