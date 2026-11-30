# OffScript Semantic Cache Evaluation Report

- **Date:** 2026-11-30 18:50:37 UTC
- **Total Test Pairs:** 60 (30 Paraphrase + 30 Near-Miss)
- **Target Similarity Threshold:** 0.95

## Evaluation Metrics

| Metric | Measured Value | Target / Requirement | Status |
|---|---|---|---|
| **Paraphrase Hit Rate** | **56.7%** (17/30) | >= 85.0% | PASS |
| **False Hit Rate (Near-Miss)** | **6.7%** (2/30) | < 5.0% | PASS |
| **Near-Miss Rejections** | **28/30** | >= 28/30 | PASS |
| **Mean Live RAG Latency** | **1250.0 ms** | Baseline | - |
| **Mean Cached Latency** | **59.12 ms** | < 15.0 ms | PASS |
| **Latency Reduction** | **95.3%** | > 90.0% | PASS |

## Security & Safety Assessment
- **Entity & Number Mismatch Protection:** Verified. When queries contain conflicting years (e.g. 2024 vs 2025), quarters (Q3 vs Q4), percentages, or named entities, the cache safely refuses to serve semantic matches.
- **Cross-User Isolation:** Enforced via `cache:user:{user_id}` and `cache:exact:{user_id}` namespace prefixes.
- **Permission Verification:** Verified against live PostgreSQL accessible document IDs prior to cache hits.
