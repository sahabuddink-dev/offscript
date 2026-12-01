# OffScript RAG Evaluation Report — `m5_checkpoint`

- **Timestamp:** 2026-12-01T13:34:41.025449+00:00
- **Gemini Model:** `gemini-3.1-flash-lite` (API enabled: `True`)
- **Golden Set:** `backend/tests/eval/golden.jsonl` (112 questions: 99 answerable, 13 unanswerable)

## Retrieval & Generation Metrics

| Metric | All Questions | Answerable Only |
|---|---:|---:|
| **Recall@3 (Page-level)** | 0.8914 | 0.8771 |
| **Recall@5 (Page-level)** | 0.8914 | 0.8771 |
| **Recall@10 (Page-level)** | 0.8914 | 0.8771 |
| **Recall@5 (Doc-level)** | 0.9554 | — |
| **MRR** | 0.8973 | 0.8838 |
| **nDCG@5** | 0.9934 | 0.9925 |
| **Citation Precision** | 0.8884 | 0.8939 |
| **Citation Recall** | 0.9107 | 0.8990 |
| **Faithfulness** | 0.8561 | 0.8372 |
| **Answer Correctness (F1)** | 0.4514 | 0.3867 |
| **Refusal Accuracy** | 0.8571 | — |
| **Number Exact-Match** | 0.6994 | — |
| **Answer Completeness (Gemini Judge, Intent)** | 1.0 | — |
| **Answer Completeness (Gemini Judge, All Judged)** | 1.0 | — |

## Per-File Metrics Table

| File | Questions | Recall@5 | MRR | Number Exact-Match | Refusal Acc |
|---|---:|---:|---:|---:|---:|
| 1706.03762v7.pdf | 15 | 0.7889 | 0.9333 | 0.4769 | 0.6000 |
| Injection_Test.txt | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Leave_Policy_SOP.docx | 9 | 0.8889 | 0.8889 | 0.7857 | 0.8889 |
| MODULE 1 – INTRODUCTION TO DISTRIBUTED COMPUTING CONCEPTS.pdf | 29 | 0.8621 | 0.8448 | 1.0000 | 1.0000 |
| Module 5 — Cloud Computing.pdf | 14 | 1.0000 | 0.9286 | 1.0000 | 0.8571 |
| Nimbus_Launch_Plan.pptx | 7 | 0.8571 | 0.8571 | 0.8571 | 0.8571 |
| Sales_Q1_FY2024.xlsx | 8 | 0.7500 | 0.7500 | 0.4375 | 0.6250 |
| Unanswerable / Cross-Doc | 13 | 1.0000 | 1.0000 | — | 1.0000 |
| delivering-value.pdf | 15 | 0.9333 | 0.9333 | 0.7619 | 0.8000 |

## Comparison vs `reports/evaluations/phase3.json` (44 matched legacy questions)

- `phase3` Recall@5: `0.9886` -> current `0.9091`
- `phase3` MRR: `0.8902` -> current `0.875`
- `phase3` Refusal Accuracy: `0.9545` -> current `0.9545`

## Per-Stage Latency (ms)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| `embed_ms` | 40.85 | 124.19 | 116.88 |
| `dense_ms` | 13.16 | 16.22 | 16.43 |
| `sparse_ms` | 14.64 | 20.47 | 15.00 |
| `fusion_ms` | 0.24 | 0.39 | 0.26 |
| `rerank_ms` | 276.77 | 404.73 | 315.79 |
| `db_fetch_ms` | 2.37 | 3.57 | 2.43 |
| `retrieval_total_ms` | 360.66 | 511.29 | 457.69 |
| `generation_ms` | 1.60 | 26768.39 | 4824.07 |
| `total_ms` | 475.21 | 27203.40 | 5281.95 |
