"""Chunking ablation benchmark: fixed-size vs structure-aware vs hierarchical_v2.

Evaluates page-level Recall@5, MRR, and nDCG@5 on the 38 answerable golden questions
using the real BGEEmbedder, ChromaVectorIndex, PostgreSQL FTS, RRF, and BGEReranker.
Uses temporary doc_version=99 rows and an isolated Chroma collection so production data
is untouched and cleaned up automatically.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select

from app.database.connection import SessionLocal
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.processing import DocumentContent
from app.services.chunking.chunker import (
    _build_embed_text,
    chunk_document_content,
    count_real_tokens,
)
from app.services.embeddings.bge import BGEEmbedder
from app.services.evaluation.golden_eval import (
    DEFAULT_GOLDEN_PATH,
    DEFAULT_REPORT_DIR,
    _gold_page_keys,
    load_golden_questions,
)
from app.services.evaluation.metrics import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
)
from app.services.reranking.bge import BGEReranker
from app.services.retrieval import hybrid as hybrid_mod
from app.services.retrieval.hybrid import HybridRetriever
from app.services.retrieval.sparse import search_chunks_sparse as _orig_sparse_search
from app.services.vector_index.chroma import ChromaVectorIndex

TEMP_DOC_VERSION = 99


def _fixed_size_chunks(
    items: list[DocumentContent],
    doc_title: str,
    window_words: int = 350,
    overlap_words: int = 42,
) -> list[dict[str, Any]]:
    """Baseline fixed-size word window chunker across page text."""
    ordered = sorted(items, key=lambda it: it.content_order)
    words_with_pages: list[tuple[str, int | None, uuid.UUID]] = []
    for it in ordered:
        c = it.content if isinstance(it.content, dict) else {}
        txt = str(c.get("text") or "").strip()
        if not txt and isinstance(c.get("rows"), list):
            txt = " ".join(" ".join(str(x) for x in r) for r in c["rows"])
        for w in txt.split():
            words_with_pages.append((w, it.page_number, it.id))

    chunks: list[dict[str, Any]] = []
    step = max(1, window_words - overlap_words)
    for start in range(0, len(words_with_pages), step):
        slice_w = words_with_pages[start : start + window_words]
        if not slice_w:
            break
        text = " ".join(w for w, _, _ in slice_w)
        pages = [p for _, p, _ in slice_w if p is not None]
        elem_ids = list(dict.fromkeys(eid for _, _, eid in slice_w))
        chunks.append(
            {
                "id": uuid.uuid4(),
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
                "section_path": "root",
                "content_type": "paragraph",
                "text": text,
                "embed_text": f"Document: {doc_title}\n{text}",
                "token_count": count_real_tokens(text),
                "element_ids": elem_ids,
                "strategy": "fixed_size",
                "is_parent": False,
            }
        )
        if start + window_words >= len(words_with_pages):
            break
    return chunks


def _structure_aware_v1_chunks(
    items: list[DocumentContent],
    doc_title: str,
    target_words: int = 350,
) -> list[dict[str, Any]]:
    """Flat word-count structure-aware chunker (v1) without sentence packing or BGE token budgets."""
    ordered = sorted(items, key=lambda it: it.content_order)
    chunks: list[dict[str, Any]] = []
    cur_section = "root"
    buf_words: list[str] = []
    buf_pages: list[int] = []
    buf_eids: list[uuid.UUID] = []

    def _flush() -> None:
        nonlocal buf_words, buf_pages, buf_eids
        if not buf_words:
            return
        text = " ".join(buf_words)
        chunks.append(
            {
                "id": uuid.uuid4(),
                "page_start": min(buf_pages) if buf_pages else None,
                "page_end": max(buf_pages) if buf_pages else None,
                "section_path": cur_section,
                "content_type": "paragraph",
                "text": text,
                "embed_text": _build_embed_text(doc_title, cur_section, text),
                "token_count": count_real_tokens(text),
                "element_ids": list(dict.fromkeys(buf_eids)),
                "strategy": "structure_aware",
                "is_parent": False,
            }
        )
        buf_words, buf_pages, buf_eids = [], [], []

    for it in ordered:
        c = it.content if isinstance(it.content, dict) else {}
        if it.content_type in ("heading", "title"):
            _flush()
            cur_section = str(c.get("text") or "root")
            continue
        txt = str(c.get("text") or "").strip()
        if not txt and isinstance(c.get("rows"), list):
            txt = " ".join(" ".join(str(x) for x in r) for r in c["rows"])
        if not txt:
            continue
        for w in txt.split():
            buf_words.append(w)
            if it.page_number is not None:
                buf_pages.append(it.page_number)
            buf_eids.append(it.id)
            if len(buf_words) >= target_words:
                _flush()
    _flush()
    return chunks


def run_ablation() -> dict[str, Any]:
    questions = [q for q in load_golden_questions(DEFAULT_GOLDEN_PATH) if q.is_answerable]
    doc_ids = sorted({uuid.UUID(q.expected_doc_id) for q in questions if q.expected_doc_id})

    import chromadb

    embedder = BGEEmbedder()
    reranker = BGEReranker()

    strategies = ["fixed_size", "structure_aware", "hierarchical_v2"]
    results_summary: dict[str, dict[str, Any]] = {}

    def _ablation_sparse_search(
        db: Any,
        query: str,
        *,
        allowed_document_ids: Any,
        limit: int = 10,
    ) -> list[Any]:
        rows = _orig_sparse_search(
            db,
            query,
            allowed_document_ids=allowed_document_ids,
            limit=max(limit * 4, 40),
        )
        return [r for r in rows if r.doc_version == TEMP_DOC_VERSION][:limit]

    hybrid_mod.search_chunks_sparse = _ablation_sparse_search  # type: ignore[assignment]
    try:
        for strat in strategies:
            with SessionLocal() as db:
                # Clear temp version chunks
                db.execute(
                    delete(Chunk).where(
                        Chunk.doc_id.in_(doc_ids),
                        Chunk.doc_version == TEMP_DOC_VERSION,
                    )
                )
                db.flush()

                all_records: list[Chunk] = []
                for did in doc_ids:
                    doc = db.get(Document, did)
                    items = list(
                        db.scalars(
                            select(DocumentContent)
                            .where(DocumentContent.document_id == did)
                            .order_by(DocumentContent.content_order)
                        ).all()
                    )
                    if strat == "fixed_size":
                        raw_chunks = _fixed_size_chunks(items, doc.filename)
                    elif strat == "structure_aware":
                        raw_chunks = _structure_aware_v1_chunks(items, doc.filename)
                    else:
                        raw_chunks = chunk_document_content(
                            items,
                            document_title=doc.filename,
                            strategy_name="hierarchical_v2",
                            doc_version=TEMP_DOC_VERSION,
                            owner_id=doc.owner_id,
                            include_parents=True,
                        )
                    for ch in raw_chunks:
                        rec = Chunk(
                            id=ch["id"],
                            doc_id=did,
                            doc_version=TEMP_DOC_VERSION,
                            owner_id=doc.owner_id,
                            page_start=ch.get("page_start"),
                            page_end=ch.get("page_end"),
                            section_path=ch.get("section_path", "root"),
                            content_type=ch.get("content_type", "paragraph"),
                            text=ch["text"],
                            embed_text=ch["embed_text"],
                            token_count=ch["token_count"],
                            token_count_real=ch.get("token_count_real", ch["token_count"]),
                            has_noise_ratio=ch.get("has_noise_ratio", 0.0),
                            element_ids=ch.get("element_ids") or [],
                            strategy=strat,
                            is_parent=bool(ch.get("is_parent", False)),
                            parent_chunk_id=ch.get("parent_chunk_id"),
                        )
                        all_records.append(rec)

                db.add_all(all_records)
                db.flush()

                # Index only temp version non-parent chunks in isolated in-memory Chroma
                vector_index = ChromaVectorIndex(
                    embedder=embedder,
                    client=chromadb.EphemeralClient(),
                )
                for did in doc_ids:
                    doc_chunks = [c for c in all_records if c.doc_id == did and not c.is_parent]
                    vector_index.reindex_document_version(
                        doc_chunks, doc_id=did, doc_version=TEMP_DOC_VERSION
                    )
                db.commit()

                # Evaluate retrieval (filter sparse/dense by doc_version=99 via retriever)
                # Note: vector_index only contains TEMP_DOC_VERSION chunks;
                # for sparse, we evaluate HybridRetriever with min_rerank_score=0.05
                retriever = HybridRetriever(
                    embedder=embedder,
                    vector_index=vector_index,
                    reranker=reranker,
                    min_rerank_score=0.05,
                )

                r5_list: list[float] = []
                mrr_list: list[float] = []
                ndcg_list: list[float] = []
                for q in questions:
                    resp = retriever.retrieve(
                        db,
                        q.question,
                        top_k=5,
                        allowed_document_ids=doc_ids,
                    )
                    seen_pk: set[str] = set()
                    ret_keys: list[str] = []
                    for r in resp.results:
                        ps = r.page_start
                        pe = r.page_end or ps
                        pages = list(range(int(ps), int(pe) + 1)) if ps is not None else [None]
                        for p in pages:
                            pk = f"{r.doc_id}:{p}"
                            if pk not in seen_pk:
                                seen_pk.add(pk)
                                ret_keys.append(pk)
                    gold_keys = _gold_page_keys(q)
                    r5_list.append(compute_recall_at_k(ret_keys, gold_keys, k=5))
                    mrr_list.append(compute_mrr(ret_keys, gold_keys))
                    ndcg_list.append(compute_ndcg_at_k(ret_keys, gold_keys, k=5))

                n_q = len(questions)
                child_cnt = sum(1 for c in all_records if not c.is_parent)
                results_summary[strat] = {
                    "chunk_count": child_cnt,
                    "recall_at_5": round(sum(r5_list) / n_q, 4),
                    "mrr": round(sum(mrr_list) / n_q, 4),
                    "ndcg_at_5": round(sum(ndcg_list) / n_q, 4),
                }
                print(
                    f"Strategy={strat}: chunks={child_cnt}, "
                    f"R@5={results_summary[strat]['recall_at_5']:.4f}, "
                    f"MRR={results_summary[strat]['mrr']:.4f}, "
                    f"nDCG@5={results_summary[strat]['ndcg_at_5']:.4f}"
                )
    finally:
        hybrid_mod.search_chunks_sparse = _orig_sparse_search  # type: ignore[assignment]
        # Cleanup temp DB rows and temporary Chroma collection
        try:
            with SessionLocal() as db:
                db.execute(
                    delete(Chunk).where(
                        Chunk.doc_id.in_(doc_ids),
                        Chunk.doc_version == TEMP_DOC_VERSION,
                    )
                )
                db.commit()
        except Exception:
            pass

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "answerable_questions": len(questions),
        "strategies": results_summary,
    }
    DEFAULT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_REPORT_DIR / "ablation.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    md_lines = [
        "# OffScript Chunking Ablation Report",
        "",
        f"- **Timestamp:** {payload['timestamp']}",
        f"- **Evaluation Scope:** {len(questions)} answerable golden questions (page-level)",
        "",
        "| Strategy | Child Chunks | Recall@5 | MRR | nDCG@5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for strat, m in results_summary.items():
        md_lines.append(
            f"| `{strat}` | {m['chunk_count']} | {m['recall_at_5']:.4f} | {m['mrr']:.4f} | {m['ndcg_at_5']:.4f} |"
        )
    md_lines.append("")
    with open(DEFAULT_REPORT_DIR / "ablation.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print("Saved reports/evaluations/ablation.{json,md}")
    return payload


if __name__ == "__main__":
    run_ablation()
