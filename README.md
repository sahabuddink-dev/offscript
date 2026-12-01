# OffScript — Enterprise Document Intelligence & Knowledge Platform

OffScript is an enterprise-grade Document Intelligence, Hybrid Retrieval-Augmented Generation (RAG), and Knowledge Platform. It extracts structured content (headings, lists, tables, code blocks, ASCII/visual diagrams) from PDF, DOCX, XLSX, and PPTX files, applies `hierarchical_v2` small-to-big chunking budgeted with the real BGE tokenizer, indexes dense (`BAAI/bge-base-en-v1.5` in ChromaDB) and sparse (PostgreSQL `tsvector` GIN FTS) representations, fuses candidates via Reciprocal Rank Fusion (RRF `k=60`), hydrates PostgreSQL chunks before Cross-Encoder reranking (`BAAI/bge-reranker-base`, `min_rerank_score=0.05`), expands child hits to parent section context (<=800 tokens), generates strictly grounded answers with Google Gemini (`gemini-3.1-flash-lite` default, configurable via `GEMINI_MODEL`) using unambiguous `[S1]`/`[S2]` citation markers, verifies numerical/date fidelity, and accelerates repeat queries via a strategy-scoped, LRU-capped Redis semantic cache.

---

## 🏛️ Architecture Overview

```mermaid
flowchart TD
    subgraph Client["Client Tier"]
        UI["React + Vite SPA\n(Citation Inspector, Content Viewer, SSE)"]
        Nginx["Nginx Reverse Proxy (:80, :5174)"]
    end

    subgraph Gateway["API & Worker Tier (backend/app/core/config.py SSOT)"]
        FastAPI["FastAPI Backend (:8001)\nRBAC, Request-ID Logs, Warmup /health"]
        Worker["RQ Background Worker\nExtract -> Clean -> hierarchical_v2 Chunk -> Index"]
        Rewriter["Conversation Query Rewriter\n(Last 3 Turns -> Standalone Query)"]
        SCache["Redis Semantic Cache\n(Normalized + BGE Vector Scan, LRU Cap=200/user,\nchunk_strategy Scoped Key, Near-Miss Guard)"]
    end

    subgraph Retrieval["Hybrid RAG & Grounding Pipeline"]
        Hybrid["Hybrid Retriever\n(Chroma Dense + PG GIN FTS -> RRF k=60)"]
        Hydrate["PostgreSQL Chunk Hydration +\nCross-Encoder Reranker (bge-reranker-base, >=0.05)"]
        Expand["Small-to-Big Parent Expansion\n(Child Evidence Cited, Parent <=800 tok to LLM)"]
        Verifier["Citation Resolver [S1]/[S2] +\nNumber/Date Fact Verifier"]
    end

    subgraph Data["Data & Storage Tier"]
        PG[("PostgreSQL 16\n(RBAC, Authoritative Parent/Child Chunks, GIN FTS)")]
        Chroma[("ChromaDB Vector Store\n(Child Chunk BGE-base-en Embeddings)")]
        Redis[("Redis 7.4\n(RQ Queue, Semantic Cache, Doc Invalidation)")]
        Storage["Local Disk / Docker Volume Storage"]
    end

    subgraph External["AI Models"]
        Gemini["Google Gemini API (gemini-3.1-flash-lite)\nRetries + Explicit degraded_mode on Failure"]
        BGE["Local BGE Models\nbge-base-en-v1.5 + bge-reranker-base"]
    end

    UI --> Nginx --> FastAPI
    FastAPI --> PG
    FastAPI --> Storage
    FastAPI --> Rewriter --> SCache
    SCache -- "Cache Hit (RBAC Re-validated)" --> FastAPI
    SCache -- "Cache Miss" --> Hybrid
    Hybrid --> Chroma
    Hybrid --> PG
    Hybrid --> Hydrate --> BGE
    Hydrate --> Expand --> Gemini --> Verifier --> SCache
    Worker --> Redis
    Worker --> PG
    Worker --> Chroma
    Worker --> BGE
    Worker --> Storage
```

---

## ⚡ Key Modules & Capabilities

### 1. Document Management & RBAC (Module 1)
- Multi-format file ingestion: PDF, DOCX, XLSX, PPTX with safe MIME validation and streaming downloads.
- Role-Based Access Control (RBAC): User isolation, JWT access & refresh tokens, fail-closed `404` on unauthorized access, and granular read sharing via `document_shares`.
- Atomic deletion integrity across PostgreSQL, disk storage, ChromaDB vectors, and semantic cache invalidation.

### 2. Extraction & `hierarchical_v2` Chunking (Module 2 + Phases 1–2)
- **Structure-Preserving Extractors:** PyMuPDF block/font/table layout analysis (`pymupdf`), `python-docx`, `openpyxl`, `python-pptx`, plus OCR fallback and optional Gemini Vision descriptions for figures/ASCII diagrams.
- **Text Noise Cleaner (`cleaner.py`):** Strips orphan bullet glyphs, leaked list numbering artifacts, and excessive control whitespace prior to indexing.
- **`hierarchical_v2` Small-to-Big Chunking (`chunker.py`):**
  - Token-budgeted against the real `BAAI/bge-base-en-v1.5` tokenizer (~250–300 target, 400 max, 60 min child tokens; 1–2 sentence overlap strictly inside the same section).
  - Respects section trees and Level-1 heading/Q&A boundaries (never merges distinct top-level topics into one chunk).
  - Keeps small tables intact and splits large tables by rows while repeating headers + storing linearized FTS text; keeps code blocks and ASCII figures unbroken.
  - Prepends `Document: <title> > <section_path>` to `embed_text` while keeping clean `text` for display/FTS.
  - Indexes child chunks in ChromaDB and stores parent section chunks (<=800 tokens) in PostgreSQL for generation context expansion.
  - Resilient background processing via Redis-backed RQ workers with stale-job recovery and `python -m app.cli.rechunk` management CLI.

#### Chunking Strategy Trade-offs
| Strategy | Unit & Boundaries | Key Trade-off |
|---|---|---|
| `fixed_size` | ~350 words / 50-word overlap, layout-blind | Fewer chunks (11) that span multiple pages inflate coarse page-level Recall@5 (`1.0000`), but dilute semantic specificity (**MRR `0.6974`**, **nDCG@5 `0.7800`**) and risk exceeding the 512-token BGE window. |
| `structure_aware` | Heading/paragraph blocks with word-based splitting | Avoids cross-topic mixing (+0.1403 MRR over `fixed_size`), yet lacks exact BGE token budgeting, sentence-boundary packing, header-repeated table slicing, and parent-child context expansion. |
| `hierarchical_v2` (+ parent-child) | BGE-tokenizer budgeted child chunks (60–400 tokens) + <=800-token parent sections | Slight fragmentation overhead (65 child chunks vs 52), **but yields the best ranking quality across both MRR (`0.8728`) and nDCG@5 (`0.9001`)** while preserving full section context for Gemini synthesis. |

### 3. Hybrid Retrieval & Reranking (Module 3 + Phase 3)
- **Conversation-Aware Query Rewriting:** Rewrites follow-up prompts against the last 3 turns into standalone search queries (non-blocking fail-open on timeout).
- **Dense + Sparse Fusion:** BGE-base-en-v1.5 vectors in ChromaDB fused with PostgreSQL `tsvector` GIN FTS via Reciprocal Rank Fusion (`k=60`).
- **Pre-Rerank Hydration & Cross-Encoder Filtering:** Hydrates authoritative PostgreSQL `Chunk.text` before running `BAAI/bge-reranker-base` (capped at `RERANK_MAX_CANDIDATES=10`), filters low-relevance hits below `min_rerank_score=0.05` with dynamic top-k, and expands passing children to parent section chunks for LLM context.

### 4. Grounded AI Generation & Verification (Module 4 + Phase 3)
- Single source of truth configuration (`backend/app/core/config.py`) unifying `GEMINI_MODEL=gemini-3.1-flash-lite`, retry backoff (3 attempts on 503/429/timeouts), and `SEMANTIC_CACHE_THRESHOLD=0.86`.
- **Unambiguous `[S1]`/`[S2]` Citations:** Prompted source markers prevent collisions with bracketed numbers `[80, 75, 90]` inside technical notes or tables.
- **Explicit Refusal & `degraded_mode`:** Refuses cleanly without calling Gemini when rerank evidence falls below threshold, and returns an explicit `degraded_mode` error notice if Gemini remains unreachable after retries rather than silently masquerading raw chunks as an LLM answer.
- **Fact & Numerical Verifier:** Cross-checks claims, numbers, currencies, percentages, and dates against cited child chunks (`unsupported_numbers` warnings) and surfaces verified `evidence_snippet` text directly in the Citation Inspector.

### 5. Semantic Caching (Module 5 + Phase 4)
- Redis-backed normalized exact lookup + BGE semantic cosine similarity matching (`threshold=0.86`).
- **Strategy-Scoped Cache Keys:** Includes active `chunk_strategy` (and version namespace) so re-chunking (`rechunk`) automatically invalidates stale cached answers.
- **Near-Miss Guardrails & Reverse Invalidation:** Rejects semantic false hits differing in years, quarters, percentages, or named entities, and evicts entries when referenced documents are modified or deleted.
- **Linear Scan Limit & Per-User LRU Cap:** Semantic matching performs a linear cosine scan over the user's cached query vectors in Redis. To bound lookup latency and Redis memory per tenant without introducing an external vector cache index, entries per user are capped at **`max_entries_per_user=200`** with LRU eviction (`ZSET` access-timestamp tracking).

### 6. Evaluation, Observability & CI (Module 6 + Phases 0–5)
- **Observability:** Structured JSON logs with `X-Request-ID`, secret redaction, model warmup at startup with `/health` `model_ready`, and `GET /api/metrics`.
- **Automated Benchmarks:** 44-question class-notes/enterprise golden suite (`golden_eval.py`) and 3-way chunking ablation runner (`ablation.py`).
- **CI/CD:** GitHub Actions testing Python `3.11` and `3.14` matrices plus an end-to-end Playwright UI smoke test (`login -> upload -> process -> search -> ask -> citations`).

---

## 📊 Measured Evaluation Results

### Baseline vs After Upgrade (44-Question Golden Benchmark: 38 Answerable, 6 Unanswerable)

Measured on the live PostgreSQL 16 + ChromaDB + Redis + BGE + Gemini (`gemini-3.1-flash-lite`) stack (`reports/evaluations/baseline.json` vs `reports/evaluations/after.json`):

| Metric | Baseline (All / Ans) | After Phase 5 (All / Ans) | Delta (All) |
|---|---:|---:|---:|
| **Recall@3 (Page-level)** | `0.9773` / `0.9737` | **`0.9886`** / `0.9868` | `+0.0113` |
| **Recall@5 (Page-level)** | `1.0000` / `1.0000` | `0.9886` / `0.9868` | `-0.0114` |
| **Recall@5 (Doc-level)** | `1.0000` | **`1.0000`** | `0.0000` |
| **MRR** | `0.8466` / `0.8224` | **`0.8902`** / `0.8728` | **`+0.0436`** |
| **nDCG@5** | `0.8838` / `0.8654` | **`0.9138`** / `0.9001` | **`+0.0300`** |
| **Citation Precision** | `0.8636` / `1.0000` | **`0.9886`** / `0.9868` | **`+0.1250`** |
| **Citation Recall** | `1.0000` / `1.0000` | **`1.0000`** / `1.0000` | `0.0000` |
| **Faithfulness** | `1.0000`* / `1.0000`* | `0.9455` / `0.9369` | `-0.0545` |
| **Answer Correctness (F1)** | `0.4285` / `0.4866` | **`0.5676`** / `0.4994` | **`+0.1391` (+32.5%)** |
| **Refusal Accuracy** | `0.8636` | **`0.9545`** | **`+0.0909`** |

<sub>*Baseline faithfulness reflects legacy local raw-chunk fallback responses returned during Gemini 429 failures (`Refusal Accuracy = 0.8636`), which had 100% verbatim token overlap with source chunks; post-upgrade synthesis uses real Gemini grounded generation with `min_rerank_score=0.05` gating and retry handling.</sub>

#### Per-Stage Latency Comparison (ms)
| Stage | Baseline p50 / p95 / Mean | After Phase 5 p50 / p95 / Mean |
|---|---:|---:|
| `embed_ms` | 56.23 / 75.35 / 226.17 | 67.22 / 75.92 / 196.92 |
| `dense_ms` | 9.17 / 12.29 / 17.09 | 10.30 / 12.95 / 16.30 |
| `sparse_ms` | 7.95 / 9.66 / 9.04 | **2.96 / 6.22 / 4.37** |
| `rerank_ms` | 72.68 / 591.67 / 354.57 | 268.48 / **350.89** / 361.78 |
| `retrieval_total_ms` | 149.54 / 677.90 / 603.15 | 347.71 / **440.38** / 580.47 |
| `generation_ms` | 1184.75 / 7085.92 / 2613.56 | 2159.49 / 35414.52* / 6910.42 |
| `total_ms` | 1436.03 / 13959.95 / 3217.00 | 2511.12 / 35777.46* / 7491.09 |

<sub>*`after.md` generation p95 reflects live upstream Gemini API `503`/timeout retries captured during the run (unanswerable refusals short-circuited in `296–380 ms`).</sub>

### Chunking Strategy Ablation (38 Answerable Golden Questions)

Evaluated with real `BGEEmbedder`, Chroma cosine index, PostgreSQL FTS, RRF (`k=60`), and `BGEReranker` (`reports/evaluations/ablation.json`):

| Strategy | Child Chunks | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| `fixed_size` | 11 | 1.0000 | 0.6974 | 0.7800 |
| `structure_aware` | 52 | 0.9737 | 0.8377 | 0.8726 |
| **`hierarchical_v2`** | **65** | **0.9868** | **0.8728** | **0.9001** |

### Module 6 & Semantic Cache Benchmarks

| Benchmark | Key Measured Results | Source |
|---|---|---|
| **Module 6 Enterprise Corpus (100 Qs)** | Recall@3 `94.0%`, Recall@5 `99.0%`, MRR `0.9417`, nDCG@5 `0.9477`, Faithfulness `100.0%`, Refusal `96.0%` | `reports/evaluations/eval_report_*.md` |
| **Module 5 Semantic Cache (60 Pairs)** | Paraphrase Hit Rate `56.7%` (threshold `0.86`), Near-Miss Rejections `28/30` (`6.7%` false hit), Latency Reduction **`95.4%`** (live vs cached `cache_eval_report_20261201_121725.md`) | `reports/evaluations/cache_eval_report_*.md` |

---

## 🚀 Quickstart with Docker Compose

To build and start the entire multi-service production stack:

```bash
# 1. Clone repository
git clone https://github.com/sahabuddink-dev/offscript.git
cd offscript

# 2. Configure environment
cp .env.example .env

# 3. Start all services (PostgreSQL, ChromaDB, Redis, Backend, Worker, Frontend/Nginx)
docker compose up --build -d

# 4. View container status
docker compose ps
```

### Services Access:
- **Web Application:** http://localhost:80 (or http://localhost:5174)
- **FastAPI API Documentation:** http://localhost:8001/docs
- **Health & Model Readiness Endpoint:** http://localhost:8001/health
- **Metrics Endpoint:** http://localhost:8001/api/metrics
- **PostgreSQL Database:** localhost:5433
- **ChromaDB Vector Store:** localhost:8005
- **Redis Cache & Queue:** localhost:6379

---

## 🛠️ Local Development Setup

### 1. Prerequisites
- Python 3.11+ (tested on 3.11 and 3.14 in CI)
- Node.js 20+ and npm
- Docker Desktop (for Postgres, Redis, Chroma)

### 2. Start Data Infrastructure
```bash
docker compose up -d postgres redis chroma
```

### 3. Backend Setup
```bash
cd backend

# Create and activate virtual environment
python3 -m venv ../.venv
source ../.venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run database migrations
PYTHONPATH=. alembic upgrade head

# Start FastAPI development server
uvicorn app.main:app --reload --port 8001
```

### 4. Background Worker Setup
In a separate terminal:
```bash
source .venv/bin/activate
python -m app.workers.run_worker
```

### 5. Frontend Setup
In a separate terminal:
```bash
cd frontend
npm install
npm run dev
```

---

## 🧪 Testing, Evaluation & Maintenance CLI

```bash
# Unit and API integration tests (171 backend tests + 13 semantic cache tests)
PYTHONPATH=backend .venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=backend .venv/bin/python -m unittest discover -s tests/semantic_cache -p "test_*.py" -v

# Re-chunk existing processed documents using hierarchical_v2 without re-uploading
PYTHONPATH=backend .venv/bin/python -m app.cli.rechunk --all

# Run golden evaluation benchmark (44 questions) and 3-way chunking ablation
PYTHONPATH=backend .venv/bin/python -m app.services.evaluation.golden_eval --output-prefix after
PYTHONPATH=backend .venv/bin/python -m app.services.evaluation.ablation

# Run Module 5 Semantic Cache evaluation benchmark
PYTHONPATH=backend .venv/bin/python -m app.services.semantic_cache.evaluator

# Verify frontend build & Playwright E2E smoke test
cd frontend && npm run build
cd frontend && npx playwright test e2e/smoke.spec.js
```

---

## 📡 API Reference

### Authentication (`/api/auth`)
- `POST /api/auth/register`: Create user account.
- `POST /api/auth/login`: Exchange credentials for JWT access and refresh tokens.
- `POST /api/auth/refresh`: Refresh access token.
- `GET /api/auth/me`: Fetch authenticated user profile.

### Documents (`/api/documents`)
- `POST /api/documents/upload`: Upload file (PDF, DOCX, XLSX, PPTX).
- `GET /api/documents/`: List accessible documents.
- `GET /api/documents/{id}`: Document metadata and processing status.
- `GET /api/documents/{id}/download`: Stream original file bytes with Content-Disposition.
- `POST /api/documents/{id}/process`: Enqueue document extraction and indexing.
- `DELETE /api/documents/{id}`: Delete document, chunks, vectors, and invalidate cache.
- `POST /api/documents/{id}/share`: Grant document access to another user.

### Retrieval (`/api/retrieval`)
- `POST /api/retrieval/query`: Hybrid dense+sparse search with RRF and Cross-Encoder reranking.

### AI Assistant & Persistent Chat (`/api/chat`)
- `POST /api/chat/sessions`: Create new conversation session.
- `GET /api/chat/sessions`: List user chat sessions.
- `GET /api/chat/sessions/{id}`: Fetch session message history.
- `DELETE /api/chat/sessions/{id}`: Delete conversation session.
- `POST /api/chat/sessions/{id}/messages`: Non-streaming grounded Q&A with `[S1]`/`[S2]` citations, query rewriting, and semantic cache.
- `POST /api/chat/sessions/{id}/messages/stream`: Server-Sent Events (SSE) token streaming.

### Observability (`/health`, `/api/metrics`)
- `GET /health`: Liveness + `model_ready` status after startup warmup.
- `GET /api/metrics`: Real-time system health, request distributions, stage latencies, Gemini token consumption, and semantic cache hit ratios.

---

## 🔒 Security & Data Privacy

1. **Strict User Isolation:** All chat sessions, documents, and semantic cache keys are scoped to the authenticated user ID.
2. **Fail-Closed Access Control:** Allowed document IDs are resolved strictly server-side using PostgreSQL ownership and `document_shares`; unauthorized requests return `404` or fail closed.
3. **Sensitive Data Redaction:** Passwords, JWT secrets, authorization tokens, and raw document contents are masked from logs.
4. **Anti-Prompt Injection:** All document content is enclosed as untrusted data; LLM system instructions explicitly forbid following commands embedded in uploaded documents.

---

## Next 5 Engineering Improvements
1. **GPU / ONNX Inference Serving:** Offload `bge-base-en-v1.5` and `bge-reranker-base` to ONNX Runtime or GPU workers to drop `rerank_ms` under `50 ms`.
2. **HNSW Cache Index (Redis Stack / pgvector):** Replace per-user linear vector scans if cache caps expand beyond `200` entries per user.
3. **Model Routing & MCP Exposure:** Route simple lookups to lightweight models and expose hybrid retrieval as a Model Context Protocol (MCP) tool.
4. **LLM-as-a-Judge CI Grading:** Complement lexical Answer Correctness F1 with structured faithfulness/completeness rubrics in automated evals.
5. **Distributed Redis Sentinel/Cluster:** Upgrade single-instance Redis in Docker Compose for multi-node HA.

---

## Known Limitations & Engineering Trade-offs

1. **Semantic Cache Linear Scan:** Per-user semantic cache matching scans up to `max_entries_per_user=200` cached query vectors linearly in Redis (kept bounded via per-user LRU eviction). Scaling to thousands of unique queries per user would motivate an HNSW/Redis Stack vector index.
2. **Upstream Gemini Latency & Availability Variance:** Live `generation_ms` p95 (`35.4s` in `after.json`) reflects transient upstream Gemini API `503`/timeout retries; OffScript surfaces an explicit `degraded_mode` error when retries exhaust rather than returning ungrounded text.
3. **CPU Inference Latency vs Retrieval Quality:** Running `BAAI/bge-base-en-v1.5` and `BAAI/bge-reranker-base` on CPU puts `rerank_ms` p50 at `268.48 ms` (capped at `RERANK_MAX_CANDIDATES=10`); GPU/ONNX runtime would reduce retrieval latency further.
4. **Lexical F1 Answer Correctness Signal:** Token-overlap F1 (`0.5676` all / `0.4994` answerable) under-scores verbose or well-structured paraphrases against short reference strings; pairing it with LLM-as-a-judge rubrics is recommended for grading nuanced synthesis.
5. **Scanned PDF OCR Dependency:** Native digital PDFs and DOCX/XLSX/PPTX files extract deterministically via layout parsing, whereas image-only PDF pages depend on optional `pytesseract` / Gemini Vision configuration.

---

## Resume-Ready Highlights (Verified Measured Results)

- Engineered **OffScript**, a multi-tenant Hybrid RAG platform (FastAPI, PostgreSQL 16 `tsvector` GIN FTS, ChromaDB, Redis RQ, React/Vite) enforcing fail-closed RBAC and atomic cross-store vector deletion.
- Designed a structure-preserving PDF/Office extractor and BGE-tokenizer-budgeted `hierarchical_v2` small-to-big chunker, improving retrieval **MRR from `0.6974` (`fixed_size`) and `0.8377` (`structure_aware`) to `0.8728`** (+25.2% over fixed-size) and **nDCG@5 to `0.9001`** on a 38-question ablation.
- Fixed Cross-Encoder (`bge-reranker-base`) scoring via pre-rerank PostgreSQL hydration and `min_rerank_score=0.05` gating, boosting end-to-end **MRR from `0.8466` to `0.8902`**, **Citation Precision from `0.8636` to `0.9886`**, **Answer Correctness F1 by +32.5% (`0.4285` to `0.5676`)**, and cutting `retrieval_total_ms` p95 by **35.0%** (`677.90 ms` to `440.38 ms`) across 44 golden benchmark queries.
- Eliminated hallucinated citations and silent raw-chunk fallbacks by implementing `[S1]`/`[S2]` citation verification, conversation-aware query rewriting, retry backoff with explicit `degraded_mode`, raising **Refusal Accuracy from `0.8636` to `0.9545`**.
- Built a user-isolated Redis semantic cache (`threshold=0.86`) with entity/numeric near-miss guardrails (`28/30` rejections), `chunk_strategy`-scoped invalidation, and a `200`-entry per-user LRU cap, achieving a **56.7% paraphrase hit rate** and **95.4% cached latency reduction**.
