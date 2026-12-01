# OffScript RAG Evaluation Report — `baseline`

- **Timestamp:** 2026-11-30T20:15:56.274094+00:00
- **Gemini Model:** `gemini-3.1-flash-lite` (API enabled: `True`)
- **Golden Set:** `backend/tests/eval/golden.jsonl` (44 questions: 38 answerable, 6 unanswerable)

## Retrieval & Generation Metrics

| Metric | All Questions | Answerable Only |
|---|---:|---:|
| **Recall@3 (Page-level)** | 0.9773 | 0.9737 |
| **Recall@5 (Page-level)** | 1.0000 | 1.0000 |
| **Recall@10 (Page-level)** | 1.0000 | 1.0000 |
| **Recall@5 (Doc-level)** | 1.0000 | — |
| **MRR** | 0.8466 | 0.8224 |
| **nDCG@5** | 0.8838 | 0.8654 |
| **Citation Precision** | 0.8636 | 1.0000 |
| **Citation Recall** | 1.0000 | 1.0000 |
| **Faithfulness** | 1.0000 | 1.0000 |
| **Answer Correctness (F1)** | 0.4285 | 0.4866 |
| **Refusal Accuracy** | 0.8636 | — |

## Per-Stage Latency (ms)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| `embed_ms` | 56.23 | 75.35 | 226.17 |
| `dense_ms` | 9.17 | 12.29 | 17.09 |
| `sparse_ms` | 7.95 | 9.66 | 9.04 |
| `fusion_ms` | 0.10 | 0.15 | 0.11 |
| `rerank_ms` | 72.68 | 591.67 | 354.57 |
| `db_fetch_ms` | 4.12 | 5.91 | 4.60 |
| `retrieval_total_ms` | 149.54 | 677.90 | 603.15 |
| `generation_ms` | 1184.75 | 7085.92 | 2613.56 |
| `total_ms` | 1436.03 | 13959.95 | 3217.00 |
