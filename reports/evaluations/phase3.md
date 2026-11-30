# OffScript RAG Evaluation Report — `phase3`

- **Timestamp:** 2026-11-30T20:41:22.935182+00:00
- **Gemini Model:** `gemini-3.1-flash-lite` (API enabled: `True`)
- **Golden Set:** `backend/tests/eval/golden.jsonl` (44 questions: 38 answerable, 6 unanswerable)

## Retrieval & Generation Metrics

| Metric | All Questions | Answerable Only |
|---|---:|---:|
| **Recall@3 (Page-level)** | 0.9886 | 0.9868 |
| **Recall@5 (Page-level)** | 0.9886 | 0.9868 |
| **Recall@10 (Page-level)** | 0.9886 | 0.9868 |
| **Recall@5 (Doc-level)** | 1.0000 | — |
| **MRR** | 0.8902 | 0.8728 |
| **nDCG@5** | 0.9138 | 0.9001 |
| **Citation Precision** | 0.9886 | 0.9868 |
| **Citation Recall** | 1.0000 | 1.0000 |
| **Faithfulness** | 0.9455 | 0.9369 |
| **Answer Correctness (F1)** | 0.5681 | 0.4999 |
| **Refusal Accuracy** | 0.9545 | — |

## Per-Stage Latency (ms)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| `embed_ms` | 63.28 | 77.42 | 206.41 |
| `dense_ms` | 10.64 | 13.77 | 17.69 |
| `sparse_ms` | 3.10 | 6.99 | 4.49 |
| `fusion_ms` | 0.19 | 0.35 | 0.21 |
| `rerank_ms` | 268.91 | 352.30 | 373.01 |
| `db_fetch_ms` | 1.95 | 2.99 | 2.10 |
| `retrieval_total_ms` | 346.79 | 437.20 | 602.90 |
| `generation_ms` | 2031.92 | 31734.65 | 6311.23 |
| `total_ms` | 2322.36 | 32049.35 | 6914.42 |
