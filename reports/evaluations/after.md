# OffScript RAG Evaluation Report — `after`

- **Timestamp:** 2026-12-01T06:37:12.592358+00:00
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
| **Answer Correctness (F1)** | 0.5676 | 0.4994 |
| **Refusal Accuracy** | 0.9545 | — |

## Per-Stage Latency (ms)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| `embed_ms` | 67.22 | 75.92 | 196.92 |
| `dense_ms` | 10.30 | 12.95 | 16.30 |
| `sparse_ms` | 2.96 | 6.22 | 4.37 |
| `fusion_ms` | 0.20 | 0.32 | 0.21 |
| `rerank_ms` | 268.48 | 350.89 | 361.78 |
| `db_fetch_ms` | 1.90 | 3.10 | 2.11 |
| `retrieval_total_ms` | 347.71 | 440.38 | 580.47 |
| `generation_ms` | 2159.49 | 35414.52 | 6910.42 |
| `total_ms` | 2511.12 | 35777.46 | 7491.09 |
