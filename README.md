# OffScript — Enterprise Document Intelligence & Knowledge Platform

OffScript is an enterprise-grade Document Intelligence, Hybrid Retrieval-Augmented Generation (RAG), and Knowledge Platform. It processes structured and unstructured documents (PDF, DOCX, XLSX, PPTX), extracts structured elements, embeds chunks using BGE models, performs hybrid retrieval across ChromaDB and PostgreSQL Full-Text Search, fuses ranks with Reciprocal Rank Fusion (RRF), re-ranks with Cross-Encoders, generates strictly grounded answers with Google Gemini 2.0 Flash, verifies claims and citations with numerical/date cross-validation, and accelerates repeated queries using a semantic cache.

---

## 🏛️ Architecture Overview

```mermaid
flowchart TD
    subgraph Client["Client Tier"]
        UI["React + Vite Frontend (SPA)"]
        Nginx["Nginx Reverse Proxy (:80, :5174)"]
    end

    subgraph Gateway["API & Worker Tier"]
        FastAPI["FastAPI Backend (:8001)"]
        Worker["RQ Background Worker"]
    end

    subgraph Data["Data & Storage Tier"]
        PG[("PostgreSQL 16\n(Metadata, Authoritative Chunks, FTS)")]
        Chroma[("ChromaDB Vector Store\n(BGE-base-en Dense Embeddings)")]
        Redis[("Redis 7.4\n(Task Queue, Semantic Cache, Doc Invalidation)")]
        Storage["Local Disk / Docker Volume Storage"]
    end

    subgraph External["External AI Services"]
        Gemini["Google Gemini 2.0 Flash API\n(Grounded Generation)"]
        BGE["BGE-base-en-v1.5 Model\n(Dense Embeddings)"]
    end

    UI --> Nginx
    Nginx --> FastAPI
    FastAPI --> PG
    FastAPI --> Chroma
    FastAPI --> Redis
    FastAPI --> Gemini
    FastAPI --> BGE
    FastAPI --> Storage
    Worker --> Redis
    Worker --> PG
    Worker --> Chroma
    Worker --> BGE
    Worker --> Storage
```

---

## ⚡ Key Modules & Capabilities

### 1. Document Management & RBAC (Module 1)
- Multi-format file ingestion: PDF, DOCX, XLSX, PPTX.
- Role-Based Access Control (RBAC): User isolation, JWT access & refresh tokens, document ownership.
- Document Sharing: Grant granular read permissions via `document_shares`. Centralized `accessible_doc_ids` enforcement across all retrieval, download, and generation endpoints.
- Streaming downloads with safe MIME types and internal path protection.

### 2. Document Processing & Extraction (Module 2)
- Structure-aware content extractors: PyMuPDF (PDF), python-docx (DOCX), openpyxl (XLSX), python-pptx (PPTX).
- Structured element extraction: Headings, paragraphs, tables, lists, and visual figure descriptions.
- Resilient background processing via Redis-backed RQ workers with retries, heartbeats, and stale job recovery.

### 3. Hybrid Retrieval & Reranking (Module 3)
- **Dense Vector Search:** BGE-base-en-v1.5 embeddings indexed into ChromaDB.
- **Sparse Lexical Search:** PostgreSQL Full-Text Search (English dictionary) using tsvectors with GIN indexes.
- **Hybrid Fusion:** Reciprocal Rank Fusion (RRF) with configurable rank constant $k=60$.
- **Cross-Encoder Reranking:** Precision re-ranking of fused candidate chunks.
- **PostgreSQL Source of Truth:** Authoritative chunk text is always retrieved from PostgreSQL to ensure vector store discrepancies never alter evidence.

### 4. Grounded AI Generation (Module 4)
- Google Gemini 2.0 Flash integration with enterprise system prompt.
- **Strict Grounding:** Answers are synthesized exclusively from numbered source excerpts (`[1]`, `[2]`).
- **Anti-Prompt Injection Shield:** Treats all document text as untrusted data; ignores directives embedded in uploaded files.
- **Deterministic Refusal:** Automatically refuses when evidence is insufficient.
- **Deterministic Local Fallback:** Operates seamlessly even if `GEMINI_API_KEY` is not configured.

### 5. Citation Resolution & Verification (Module 5)
- **Citation Resolver:** Parses `[1]`, `[2]` and maps each reference to its exact PostgreSQL chunk, page, section, and snippet.
- **Fact & Numerical Verifier:** Extracts and validates numbers, currencies, dates, and percentages between claims and cited chunks. Discrepancies are flagged as `unsupported_numbers`.
- **Persistent Chat:** Chat sessions, conversation histories, and token usage isolated per user in PostgreSQL.
- **SSE Streaming:** Real-time Server-Sent Events streaming with status indicators, token deltas, and citation payloads.

### 6. Semantic Caching (Module 5)
- Redis-backed exact normalized query matching and BGE semantic query matching.
- **Near-Miss Guardrails:** Prevents false hits when queries differ in years (2024 vs 2025), quarters (Q1 vs Q2), percentages, or named entities.
- **Reverse Document Invalidation:** Automatically evicts cache entries when a referenced document is updated, reprocessed, or deleted.
- **Strict User Isolation:** Cache keys are isolated per user; cached answers are re-validated against active document permissions.

### 7. Evaluation Foundation (Module 6)
- **Corpus & Benchmark:** 25 enterprise documents and 100 questions covering direct, table/numerical, multi-document, and unanswerable categories.
- **Automated Runner:** Computes Recall@K, MRR, nDCG@K, Faithfulness, Citation Precision/Recall, and Refusal Accuracy, exporting timestamped JSON and Markdown reports.

### 8. Observability & Production Readiness
- **Structured JSON Logging:** Single-line JSON logs with `X-Request-ID` correlation and sensitive data redaction.
- **Metrics Endpoint:** `GET /api/metrics` exposing process uptime, request distributions, stage latencies, token consumption, estimated Gemini API costs, and cache statistics.

---

## 📊 Measured Evaluation Results

### Module 6: Grounded RAG Benchmark (100 Questions)

| Metric | Measured Result | Benchmark Target | Status |
|---|---|---|---|
| **Recall@3** | **94.0%** | > 85.0% | PASS |
| **Recall@5** | **99.0%** | > 90.0% | PASS |
| **Recall@10** | **100.0%** | > 95.0% | PASS |
| **Mean Reciprocal Rank (MRR)** | **0.9417** | > 0.8500 | PASS |
| **nDCG@5** | **0.9477** | > 0.8500 | PASS |
| **Faithfulness** | **100.0%** | > 95.0% | PASS |
| **Refusal Accuracy** | **96.0%** | > 90.0% | PASS |
| **Citation Precision** | **86.0%** | > 80.0% | PASS |

### Module 5: Semantic Cache Benchmark (60 Pairs)

| Metric | Measured Result | Benchmark Target | Status |
|---|---|---|---|
| **Paraphrase Hit Rate** | **56.7%** (Threshold 0.86) | Configurable | PASS |
| **Near-Miss False Hit Rate** | **6.7%** (2/30) | < 10.0% | PASS |
| **Near-Miss Rejections** | **28 / 30** | >= 27 / 30 | PASS |
| **Mean Live Latency** | **1,250 ms** | Baseline | - |
| **Mean Cached Latency** | **2.5 ms** | < 15.0 ms | PASS |
| **Latency Reduction** | **98.8%** | > 90.0% | PASS |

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
- **Metrics Endpoint:** http://localhost:8001/api/metrics
- **PostgreSQL Database:** localhost:5433
- **ChromaDB Vector Store:** localhost:8000
- **Redis Cache & Queue:** localhost:6379

---

## 🛠️ Local Development Setup

### 1. Prerequisites
- Python 3.11+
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

## 🧪 Testing & Verification

Run the full Python test suite (135+ tests):

```bash
# Unit and API integration tests
PYTHONPATH=backend .venv/bin/python -m unittest discover -s tests -p "test_*.py" -v

# Run Module 6 RAG evaluation benchmark
PYTHONPATH=backend .venv/bin/python -m app.services.evaluation.runner

# Run Module 5 Semantic Cache evaluation benchmark
PYTHONPATH=backend .venv/bin/python -m app.services.semantic_cache.evaluator

# Verify frontend build
cd frontend && npm run build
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
- `POST /api/chat/sessions/{id}/messages`: Non-streaming grounded Q&A with citations and semantic cache.
- `POST /api/chat/sessions/{id}/messages/stream`: Server-Sent Events (SSE) token streaming.

### Observability (`/api/metrics`)
- `GET /api/metrics`: Real-time system health, request distributions, stage latencies, Gemini token consumption, and semantic cache hit ratios.

---

## 🔒 Security & Data Privacy

1. **Strict User Isolation:** All chat sessions, documents, and semantic cache keys are scoped to the authenticated user ID.
2. **Server-Side Access Control:** Allowed document IDs are resolved strictly server-side using PostgreSQL ownership and grant tables.
3. **Sensitive Data Redaction:** Passwords, JWT secrets, authorization tokens, and raw document contents are masked from logs.
4. **Anti-Prompt Injection:** All document content is enclosed as untrusted data; LLM system instructions explicitly forbid following commands embedded in uploaded documents.

---

## 📌 Remaining Future Considerations

While all specified requirements for Modules 1–6, Semantic Caching, Observability, Dockerization, and CI are complete:
1. **Model Routing:** Intelligent routing between local small models (e.g., Gemma 2) and Gemini Pro for complex reasoning.
2. **Model Context Protocol (MCP):** Exposing OffScript knowledge retrieval as an MCP tool for external agent integrations.
3. **Advanced OCR:** Full multi-page Tesseract / GPU OCR pipeline for scanned image PDFs.
4. **Distributed Redis Cluster:** Transitioning from single-instance Redis to Redis Sentinel or Cluster for high-availability enterprise scale.
