# OffScript Chunking Ablation Report

- **Timestamp:** 2026-12-01T06:43:17.120019+00:00
- **Evaluation Scope:** 38 answerable golden questions (page-level)

| Strategy | Child Chunks | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| `fixed_size` | 11 | 1.0000 | 0.6974 | 0.7800 |
| `structure_aware` | 52 | 0.9737 | 0.8377 | 0.8726 |
| `hierarchical_v2` | 65 | 0.9868 | 0.8728 | 0.9001 |
