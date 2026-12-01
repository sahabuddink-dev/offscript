"""Golden-set live RAG evaluation runner for OffScript.

Evaluates the real HybridRetriever (PostgreSQL + ChromaDB + BGE + RRF + Reranker),
GeminiGenerator, and Citation Resolver/Verifier against `backend/tests/eval/golden.jsonl`.
Computes Recall@3/5/10, MRR, nDCG@5, citation precision/recall, faithfulness,
answer correctness, refusal accuracy, and p50/p95 latencies per stage.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.database.connection import SessionLocal
from app.services.citations.resolver import resolve_citations
from app.services.citations.verifier import verify_claims_against_citations
from app.services.evaluation.metrics import (
    compute_answer_correctness,
    compute_citation_metrics,
    compute_faithfulness,
    compute_mrr,
    compute_ndcg_at_k,
    compute_number_exact_match,
    compute_recall_at_k,
    compute_refusal_accuracy,
)
from app.services.generation.gemini import GeminiGenerator
from app.services.retrieval.hybrid import HybridRetriever

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_GOLDEN_PATH = REPO_ROOT / "backend" / "tests" / "eval" / "golden.jsonl"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "evaluations"


@dataclass
class GoldenQuestion:
    id: str
    category: str
    question: str
    expected_doc: str | None
    expected_doc_id: str | None
    expected_pages: list[int]
    reference_answer: str
    is_answerable: bool
    intent_type: str | None = None


def load_golden_questions(path: Path = DEFAULT_GOLDEN_PATH) -> list[GoldenQuestion]:
    questions: list[GoldenQuestion] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            questions.append(
                GoldenQuestion(
                    id=row["id"],
                    category=row["category"],
                    question=row["question"],
                    expected_doc=row.get("expected_doc"),
                    expected_doc_id=row.get("expected_doc_id"),
                    expected_pages=list(row.get("expected_pages") or []),
                    reference_answer=row["reference_answer"],
                    is_answerable=bool(row.get("is_answerable", True)),
                    intent_type=row.get("intent_type"),
                )
            )
    return questions


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a list of floats."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 2)
    val = sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)
    return round(val, 2)


def _chunk_page_keys(results: Sequence[Any] | list[Any]) -> list[str]:
    """Build (doc_id:page) keys for page-level retrieval metrics."""
    keys: list[str] = []
    for r in results:
        doc_id = str(getattr(r, "doc_id", ""))
        p_start = getattr(r, "page_start", None)
        p_end = getattr(r, "page_end", None) or p_start
        if p_start is not None:
            for p in range(int(p_start), int(p_end) + 1):
                keys.append(f"{doc_id}:{p}")
        else:
            keys.append(f"{doc_id}:None")
    return keys


def _gold_page_keys(q: GoldenQuestion) -> list[str]:
    if not q.expected_doc_id or not q.expected_pages:
        return []
    return [f"{q.expected_doc_id}:{p}" for p in q.expected_pages]


def run_golden_evaluation(
    *,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    output_prefix: str = "baseline",
    report_dir: Path = DEFAULT_REPORT_DIR,
    limit: int | None = None,
    sleep_between_calls: float = 0.2,
    judge_mode: str = "intent",
    replay: bool = False,
    max_rpm: int = 30,
) -> dict[str, Any]:
    questions = load_golden_questions(golden_path)
    if limit is not None:
        questions = questions[:limit]

    # Collect distinct expected document IDs as the evaluation corpus scope
    corpus_doc_ids = sorted(
        {uuid.UUID(q.expected_doc_id) for q in questions if q.expected_doc_id}
    )

    retriever = HybridRetriever()
    generator = GeminiGenerator(disk_cache=True, replay_only=replay, max_rpm=max_rpm)

    per_question: list[dict[str, Any]] = []
    stage_latencies: dict[str, list[float]] = {
        "embed_ms": [],
        "dense_ms": [],
        "sparse_ms": [],
        "fusion_ms": [],
        "rerank_ms": [],
        "db_fetch_ms": [],
        "retrieval_total_ms": [],
        "generation_ms": [],
        "total_ms": [],
    }

    with SessionLocal() as db:
        for idx, q in enumerate(questions, start=1):
            t_q_start = time.perf_counter()

            # 1. Retrieve top 10 so we can compute Recall@3/5/10
            retrieval_resp = retriever.retrieve(
                db,
                q.question,
                top_k=10,
                allowed_document_ids=corpus_doc_ids,
            )
            lats = retrieval_resp.latencies
            stage_latencies["embed_ms"].append(lats.embed_ms)
            stage_latencies["dense_ms"].append(lats.dense_ms)
            stage_latencies["sparse_ms"].append(lats.sparse_ms)
            stage_latencies["fusion_ms"].append(lats.fusion_ms)
            stage_latencies["rerank_ms"].append(lats.rerank_ms)
            stage_latencies["db_fetch_ms"].append(lats.db_fetch_ms)
            stage_latencies["retrieval_total_ms"].append(lats.total_ms)

            # Doc-level and page-level retrieval IDs
            retrieved_doc_ids = [str(r.doc_id) for r in retrieval_resp.results]
            gold_doc_ids = [q.expected_doc_id] if q.expected_doc_id else []

            # Deduplicate page keys preserving rank order
            seen_pk: set[str] = set()
            retrieved_page_keys: list[str] = []
            for r in retrieval_resp.results:
                p_start = r.page_start
                p_end = r.page_end or p_start
                pages_covered = (
                    list(range(int(p_start), int(p_end) + 1))
                    if p_start is not None
                    else [None]
                )
                for p in pages_covered:
                    pk = f"{r.doc_id}:{p}"
                    if pk not in seen_pk:
                        seen_pk.add(pk)
                        retrieved_page_keys.append(pk)
            gold_page_keys = _gold_page_keys(q)

            # 2. Generate answer using top 5 chunks
            top5_chunks = retrieval_resp.results[:5]
            sources_payload = [
                {
                    "chunk_id": str(r.chunk_id),
                    "doc_id": str(r.doc_id),
                    "document_filename": r.document_filename or "Document",
                    "page_start": r.page_start,
                    "page_end": r.page_end,
                    "section_path": r.section_path,
                    "content_type": r.content_type,
                    "element_ids": [str(e) for e in (r.element_ids or [])],
                    "score": r.score,
                    "text": r.text,
                    "parent_text": getattr(r, "parent_text", None),
                }
                for r in top5_chunks
            ]

            t_gen_start = time.perf_counter()
            gen_res = generator.generate(q.question, sources_payload)
            gen_ms = round((time.perf_counter() - t_gen_start) * 1000.0, 2)
            stage_latencies["generation_ms"].append(gen_ms)

            total_ms = round((time.perf_counter() - t_q_start) * 1000.0, 2)
            stage_latencies["total_ms"].append(total_ms)

            # 3. Resolve & Verify Citations
            resolved = resolve_citations(gen_res.cited_indices, sources_payload)
            claims_dicts = [
                {"text": c.text, "citation_indices": c.citation_indices}
                for c in gen_res.claims
            ]
            verification = verify_claims_against_citations(claims_dicts, sources_payload)

            cited_doc_ids = [str(c.doc_id) for c in resolved]
            evidence_texts = [s["text"] for s in sources_payload]

            # 4. Compute metrics
            # Page-level retrieval metrics (falls back to doc-level for unanswerable)
            target_gold = gold_page_keys if gold_page_keys else gold_doc_ids
            target_ret = retrieved_page_keys if gold_page_keys else retrieved_doc_ids

            r_at_3 = compute_recall_at_k(target_ret, target_gold, k=3)
            r_at_5 = compute_recall_at_k(target_ret, target_gold, k=5)
            r_at_10 = compute_recall_at_k(target_ret, target_gold, k=10)
            mrr = compute_mrr(target_ret, target_gold)
            ndcg_5 = compute_ndcg_at_k(target_ret, target_gold, k=5)

            doc_r_at_5 = compute_recall_at_k(retrieved_doc_ids, gold_doc_ids, k=5)

            cite_metrics = compute_citation_metrics(cited_doc_ids, gold_doc_ids)
            faithfulness = (
                1.0
                if gen_res.is_refusal
                else compute_faithfulness(claims_dicts, evidence_texts)
            )
            correctness = compute_answer_correctness(gen_res.answer, q.reference_answer)
            num_em = (
                compute_number_exact_match(gen_res.answer, q.reference_answer)
                if q.is_answerable
                else None
            )
            refusal_acc = compute_refusal_accuracy(gen_res.is_refusal, not q.is_answerable)

            completeness_score: float | None = None
            should_judge = q.is_answerable and (
                judge_mode == "all" or (judge_mode == "intent" and q.category == "intent")
            )
            if should_judge:
                completeness_score = generator.judge_answer_completeness(
                    q.question,
                    q.reference_answer,
                    gen_res.answer,
                )

            per_question.append(
                {
                    "id": q.id,
                    "category": q.category,
                    "intent_type": q.intent_type,
                    "question": q.question,
                    "is_answerable": q.is_answerable,
                    "is_refusal": gen_res.is_refusal,
                    "answerability": gen_res.answerability,
                    "verification_status": verification.overall_status,
                    "expected_doc": q.expected_doc or "Unanswerable / Cross-Doc",
                    "expected_doc_id": q.expected_doc_id,
                    "expected_pages": q.expected_pages,
                    "top_retrieved_pages": retrieved_page_keys[:5],
                    "cited_doc_ids": cited_doc_ids,
                    "recall_at_3": r_at_3,
                    "recall_at_5": r_at_5,
                    "recall_at_10": r_at_10,
                    "doc_recall_at_5": doc_r_at_5,
                    "mrr": mrr,
                    "ndcg_at_5": ndcg_5,
                    "citation_precision": cite_metrics["precision"],
                    "citation_recall": cite_metrics["recall"],
                    "faithfulness": faithfulness,
                    "answer_correctness": correctness,
                    "number_exact_match": num_em,
                    "answer_completeness": completeness_score,
                    "refusal_accuracy": refusal_acc,
                    "retrieval_ms": lats.total_ms,
                    "generation_ms": gen_ms,
                    "total_ms": total_ms,
                    "predicted_answer": gen_res.answer,
                    "reference_answer": q.reference_answer,
                }
            )
            comp_str = f" Comp={completeness_score}" if completeness_score is not None else ""
            print(
                f"[{idx}/{len(questions)}] {q.id} ({q.category}) "
                f"R@5={r_at_5} MRR={mrr} Faith={faithfulness} RefusalOK={refusal_acc}{comp_str} "
                f"({total_ms:.0f}ms)"
            )
            if sleep_between_calls > 0:
                time.sleep(sleep_between_calls)

    n = len(per_question) or 1
    answerable_rows = [r for r in per_question if r["is_answerable"]]
    n_ans = len(answerable_rows) or 1

    latency_summary = {
        stage: {
            "p50_ms": percentile(vals, 50),
            "p95_ms": percentile(vals, 95),
            "mean_ms": round(statistics.mean(vals), 2) if vals else 0.0,
        }
        for stage, vals in stage_latencies.items()
    }

    intent_rows = [
        r for r in per_question if r["category"] == "intent" and r.get("answer_completeness") is not None
    ]
    judged_rows = [r for r in per_question if r.get("answer_completeness") is not None]
    intent_completeness = (
        round(sum(r["answer_completeness"] for r in intent_rows) / len(intent_rows), 4)
        if intent_rows
        else None
    )
    judged_completeness = (
        round(sum(r["answer_completeness"] for r in judged_rows) / len(judged_rows), 4)
        if judged_rows
        else None
    )

    # Per-file metrics summary + comparison against phase3.json if present
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for r in per_question:
        doc_lbl = r.get("expected_doc") or "Unanswerable / Cross-Doc"
        by_doc.setdefault(doc_lbl, []).append(r)

    per_file_metrics: dict[str, dict[str, Any]] = {}
    for doc_lbl, rows_doc in sorted(by_doc.items()):
        nd = len(rows_doc) or 1
        num_rows = [r["number_exact_match"] for r in rows_doc if r.get("number_exact_match") is not None]
        per_file_metrics[doc_lbl] = {
            "count": len(rows_doc),
            "recall_at_5": round(sum(r["recall_at_5"] for r in rows_doc) / nd, 4),
            "mrr": round(sum(r["mrr"] for r in rows_doc) / nd, 4),
            "number_exact_match": round(sum(num_rows) / len(num_rows), 4) if num_rows else None,
            "refusal_accuracy": round(sum(r["refusal_accuracy"] for r in rows_doc) / nd, 4),
        }

    phase3_ref = None
    phase3_subset_cur = None
    phase3_path = report_dir / "phase3.json"
    if phase3_path.is_file():
        try:
            phase3_data = json.loads(phase3_path.read_text(encoding="utf-8"))
            phase3_ref = phase3_data.get("metrics_all")
            p3_ids = {r["id"] for r in phase3_data.get("results", []) if "id" in r}
            if p3_ids:
                sub = [r for r in per_question if r["id"] in p3_ids]
                if sub:
                    ns = len(sub)
                    phase3_subset_cur = {
                        "count": ns,
                        "recall_at_5": round(sum(r["recall_at_5"] for r in sub) / ns, 4),
                        "mrr": round(sum(r["mrr"] for r in sub) / ns, 4),
                        "refusal_accuracy": round(sum(r["refusal_accuracy"] for r in sub) / ns, 4),
                    }
        except Exception:
            phase3_ref = None

    num_all = [r["number_exact_match"] for r in answerable_rows if r.get("number_exact_match") is not None]
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "label": output_prefix,
        "gemini_model": generator.model,
        "gemini_api_enabled": bool(generator.api_key),
        "total_questions": len(per_question),
        "answerable_questions": len(answerable_rows),
        "unanswerable_questions": len(per_question) - len(answerable_rows),
        "intent_questions_judged": len(intent_rows),
        "intent_answer_completeness": intent_completeness,
        "answer_completeness_judged": judged_completeness,
        "number_exact_match": round(sum(num_all) / len(num_all), 4) if num_all else None,
        "per_file_metrics": per_file_metrics,
        "phase3_baseline": phase3_ref,
        "phase3_matched_subset": phase3_subset_cur,
        "metrics_all": {
            "recall_at_3": round(sum(r["recall_at_3"] for r in per_question) / n, 4),
            "recall_at_5": round(sum(r["recall_at_5"] for r in per_question) / n, 4),
            "recall_at_10": round(sum(r["recall_at_10"] for r in per_question) / n, 4),
            "doc_recall_at_5": round(sum(r["doc_recall_at_5"] for r in per_question) / n, 4),
            "mrr": round(sum(r["mrr"] for r in per_question) / n, 4),
            "ndcg_at_5": round(sum(r["ndcg_at_5"] for r in per_question) / n, 4),
            "citation_precision": round(sum(r["citation_precision"] for r in per_question) / n, 4),
            "citation_recall": round(sum(r["citation_recall"] for r in per_question) / n, 4),
            "faithfulness": round(sum(r["faithfulness"] for r in per_question) / n, 4),
            "answer_correctness": round(sum(r["answer_correctness"] for r in per_question) / n, 4),
            "refusal_accuracy": round(sum(r["refusal_accuracy"] for r in per_question) / n, 4),
        },
        "metrics_answerable_only": {
            "recall_at_3": round(sum(r["recall_at_3"] for r in answerable_rows) / n_ans, 4),
            "recall_at_5": round(sum(r["recall_at_5"] for r in answerable_rows) / n_ans, 4),
            "recall_at_10": round(sum(r["recall_at_10"] for r in answerable_rows) / n_ans, 4),
            "mrr": round(sum(r["mrr"] for r in answerable_rows) / n_ans, 4),
            "ndcg_at_5": round(sum(r["ndcg_at_5"] for r in answerable_rows) / n_ans, 4),
            "citation_precision": round(sum(r["citation_precision"] for r in answerable_rows) / n_ans, 4),
            "citation_recall": round(sum(r["citation_recall"] for r in answerable_rows) / n_ans, 4),
            "faithfulness": round(sum(r["faithfulness"] for r in answerable_rows) / n_ans, 4),
            "answer_correctness": round(sum(r["answer_correctness"] for r in answerable_rows) / n_ans, 4),
        },
        "latencies_ms": latency_summary,
        "results": per_question,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / f"{output_prefix}.json"
    md_path = report_dir / f"{output_prefix}.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    m_all = summary["metrics_all"]
    m_ans = summary["metrics_answerable_only"]
    md_lines = [
        f"# OffScript RAG Evaluation Report — `{output_prefix}`",
        "",
        f"- **Timestamp:** {summary['timestamp']}",
        f"- **Gemini Model:** `{summary['gemini_model']}` (API enabled: `{summary['gemini_api_enabled']}`)",
        f"- **Golden Set:** `{golden_path.relative_to(REPO_ROOT)}` ({summary['total_questions']} questions: {summary['answerable_questions']} answerable, {summary['unanswerable_questions']} unanswerable)",
        "",
        "## Retrieval & Generation Metrics",
        "",
        "| Metric | All Questions | Answerable Only |",
        "|---|---:|---:|",
        f"| **Recall@3 (Page-level)** | {m_all['recall_at_3']:.4f} | {m_ans['recall_at_3']:.4f} |",
        f"| **Recall@5 (Page-level)** | {m_all['recall_at_5']:.4f} | {m_ans['recall_at_5']:.4f} |",
        f"| **Recall@10 (Page-level)** | {m_all['recall_at_10']:.4f} | {m_ans['recall_at_10']:.4f} |",
        f"| **Recall@5 (Doc-level)** | {m_all['doc_recall_at_5']:.4f} | — |",
        f"| **MRR** | {m_all['mrr']:.4f} | {m_ans['mrr']:.4f} |",
        f"| **nDCG@5** | {m_all['ndcg_at_5']:.4f} | {m_ans['ndcg_at_5']:.4f} |",
        f"| **Citation Precision** | {m_all['citation_precision']:.4f} | {m_ans['citation_precision']:.4f} |",
        f"| **Citation Recall** | {m_all['citation_recall']:.4f} | {m_ans['citation_recall']:.4f} |",
        f"| **Faithfulness** | {m_all['faithfulness']:.4f} | {m_ans['faithfulness']:.4f} |",
        f"| **Answer Correctness (F1)** | {m_all['answer_correctness']:.4f} | {m_ans['answer_correctness']:.4f} |",
        f"| **Refusal Accuracy** | {m_all['refusal_accuracy']:.4f} | — |",
        f"| **Number Exact-Match** | {summary['number_exact_match'] if summary['number_exact_match'] is not None else '—'} | — |",
        f"| **Answer Completeness (Gemini Judge, Intent)** | {intent_completeness if intent_completeness is not None else '—'} | — |",
        f"| **Answer Completeness (Gemini Judge, All Judged)** | {judged_completeness if judged_completeness is not None else '—'} | — |",
        "",
        "## Per-File Metrics Table",
        "",
        "| File | Questions | Recall@5 | MRR | Number Exact-Match | Refusal Acc |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for doc_lbl, pm in per_file_metrics.items():
        nem_str = f"{pm['number_exact_match']:.4f}" if pm["number_exact_match"] is not None else "—"
        md_lines.append(
            f"| {doc_lbl} | {pm['count']} | {pm['recall_at_5']:.4f} | {pm['mrr']:.4f} | {nem_str} | {pm['refusal_accuracy']:.4f} |"
        )
    if phase3_ref:
        cmp_vals = phase3_subset_cur or m_all
        n_cmp = cmp_vals.get("count", len(per_question)) if phase3_subset_cur else len(per_question)
        md_lines.extend(
            [
                "",
                f"## Comparison vs `reports/evaluations/phase3.json` ({n_cmp} matched legacy questions)",
                "",
                f"- `phase3` Recall@5: `{phase3_ref.get('recall_at_5')}` -> current `{cmp_vals['recall_at_5']}`",
                f"- `phase3` MRR: `{phase3_ref.get('mrr')}` -> current `{cmp_vals['mrr']}`",
                f"- `phase3` Refusal Accuracy: `{phase3_ref.get('refusal_accuracy')}` -> current `{cmp_vals['refusal_accuracy']}`",
            ]
        )
    md_lines.extend(["", "## Per-Stage Latency (ms)", "", "| Stage | p50 (ms) | p95 (ms) | Mean (ms) |", "|---|---:|---:|---:|"])
    for stage, stats in latency_summary.items():
        md_lines.append(
            f"| `{stage}` | {stats['p50_ms']:.2f} | {stats['p95_ms']:.2f} | {stats['mean_ms']:.2f} |"
        )
    md_lines.append("")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\nSaved {json_path} and {md_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OffScript golden-set evaluation")
    parser.add_argument("--output-prefix", default="baseline")
    parser.add_argument("--golden-path", default=str(DEFAULT_GOLDEN_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--judge-mode", choices=["intent", "all", "none"], default="intent")
    parser.add_argument("--replay", action="store_true", help="Replay Gemini responses from disk cache only (0 API calls)")
    parser.add_argument("--max-rpm", type=int, default=30, help="Max Gemini requests per minute")
    args = parser.parse_args()
    run_golden_evaluation(
        golden_path=Path(args.golden_path),
        output_prefix=args.output_prefix,
        limit=args.limit,
        judge_mode=args.judge_mode,
        replay=args.replay,
        max_rpm=args.max_rpm,
    )
