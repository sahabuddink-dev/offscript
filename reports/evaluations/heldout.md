# OffScript RAG Evaluation Report — `heldout`

- **Timestamp:** 2026-12-01T07:38:10.681866+00:00
- **Gemini Model:** `gemini-3.1-flash-lite` (API enabled: `True`)
- **Golden Set:** `backend/tests/eval/heldout.jsonl` (10 questions: 9 answerable, 1 unanswerable)

## Retrieval & Generation Metrics

| Metric | All Questions | Answerable Only |
|---|---:|---:|
| **Recall@3 (Page-level)** | 0.9500 | 0.9444 |
| **Recall@5 (Page-level)** | 1.0000 | 1.0000 |
| **Recall@10 (Page-level)** | 1.0000 | 1.0000 |
| **Recall@5 (Doc-level)** | 1.0000 | — |
| **MRR** | 0.9000 | 0.8889 |
| **nDCG@5** | 0.9059 | 0.8954 |
| **Citation Precision** | 0.8000 | 0.7778 |
| **Citation Recall** | 0.8000 | 0.7778 |
| **Faithfulness** | 0.8789 | 0.8654 |
| **Answer Correctness (F1)** | 0.4358 | 0.3731 |
| **Refusal Accuracy** | 1.0000 | — |
| **Answer Completeness (Gemini Judge, Intent)** | 0.7143 | — |
| **Answer Completeness (Gemini Judge, All Judged)** | 0.7778 | — |

## Per-Stage Latency (ms)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| `embed_ms` | 69.40 | 3604.93 | 709.83 |
| `dense_ms` | 11.99 | 186.74 | 43.66 |
| `sparse_ms` | 3.85 | 28.78 | 8.65 |
| `fusion_ms` | 0.19 | 0.20 | 0.17 |
| `rerank_ms` | 323.74 | 2729.10 | 756.27 |
| `db_fetch_ms` | 2.26 | 2.92 | 2.31 |
| `retrieval_total_ms` | 403.01 | 6531.53 | 1516.36 |
| `generation_ms` | 24391.21 | 54581.47 | 23428.83 |
| `total_ms` | 24719.17 | 54964.20 | 24945.36 |
