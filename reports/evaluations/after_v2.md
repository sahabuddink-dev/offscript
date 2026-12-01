# OffScript RAG Evaluation Report — `after_v2`

- **Timestamp:** 2026-12-01T07:46:27.704971+00:00
- **Gemini Model:** `gemini-3.1-flash-lite` (API enabled: `True`)
- **Golden Set:** `backend/tests/eval/golden.jsonl` (49 questions: 43 answerable, 6 unanswerable)

## Retrieval & Generation Metrics

| Metric | All Questions | Answerable Only |
|---|---:|---:|
| **Recall@3 (Page-level)** | 1.0000 | 1.0000 |
| **Recall@5 (Page-level)** | 1.0000 | 1.0000 |
| **Recall@10 (Page-level)** | 1.0000 | 1.0000 |
| **Recall@5 (Doc-level)** | 1.0000 | — |
| **MRR** | 0.9184 | 0.9070 |
| **nDCG@5** | 0.9410 | 0.9328 |
| **Citation Precision** | 0.9082 | 0.8953 |
| **Citation Recall** | 0.9184 | 0.9070 |
| **Faithfulness** | 0.9589 | 0.9532 |
| **Answer Correctness (F1)** | 0.5158 | 0.4482 |
| **Refusal Accuracy** | 0.9796 | — |
| **Answer Completeness (Gemini Judge, Intent)** | 1.0 | — |
| **Answer Completeness (Gemini Judge, All Judged)** | 1.0 | — |

## Per-Stage Latency (ms)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| `embed_ms` | 61.21 | 157.23 | 226.13 |
| `dense_ms` | 10.65 | 14.26 | 17.43 |
| `sparse_ms` | 3.07 | 4.91 | 4.03 |
| `fusion_ms` | 0.18 | 0.39 | 0.20 |
| `rerank_ms` | 317.11 | 401.21 | 402.31 |
| `db_fetch_ms` | 1.77 | 3.51 | 2.13 |
| `retrieval_total_ms` | 394.71 | 576.43 | 652.02 |
| `generation_ms` | 2010.31 | 40726.96 | 8512.96 |
| `total_ms` | 2377.48 | 45574.67 | 9165.23 |
