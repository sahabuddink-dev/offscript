# OffScript

OffScript is a document intelligence and Retrieval-Augmented Generation (RAG) platform built with FastAPI, PostgreSQL (`pgvector`), Redis, RQ, and React. It ingests multi-format documents, indexes heading-aware parent-child chunks with dense and sparse representations, and answers questions with verified source citations.

## Features

- **Document Extraction & OCR**: Supports PDF (PyMuPDF), DOCX (`python-docx`), XLSX (`openpyxl`), PPTX (`python-pptx`), TXT, and CSV, with Tesseract OCR fallback for scanned PDF pages and images.
- **Hierarchical Chunking**: Heading-aware parent-child chunking (`hierarchical_v3`) with BGE token budgeting, table row splitting with repeated headers, and source location metadata.
- **Hybrid Retrieval & Reranking**: Combines 768-dimensional `BAAI/bge-base-en-v1.5` dense search in PostgreSQL `pgvector`, PostgreSQL full-text sparse search (`simple` + `english`), Reciprocal Rank Fusion (RRF), and `BAAI/bge-reranker-base` cross-encoder reranking.
- **Grounded Generation & Citations**: Generates answers via Gemini (`gemini-3.1-flash-lite` default) with claim-to-citation verification and explicit refusal when evidence is insufficient.
- **Exact-Match Answer Cache**: Redis-backed exact-match caching with TTL, per-user LRU eviction, permission/version checks, and reverse document invalidation.
- **Background Processing**: Asynchronous document extraction, chunking, and embedding via Redis and RQ workers (with `DISABLE_RQ_WORKER=true` inline fallback for local testing).
- **Authentication & Permissions**: JWT access/refresh tokens, document ownership, and per-user document sharing.
- **Storage Flexibility**: Supports local filesystem storage or private Supabase Storage (`supabase://` URIs) alongside Supabase PostgreSQL.

## Technology Stack

- **Backend**: Python 3.11+, FastAPI, SQLAlchemy 2, Alembic, Pydantic
- **Database & Vector Search**: PostgreSQL 16 + `pgvector`
- **Cache & Queue**: Redis 7, RQ
- **ML / Retrieval**: `sentence-transformers` (`BAAI/bge-base-en-v1.5`, `BAAI/bge-reranker-base`), Gemini API
- **Extraction & OCR**: PyMuPDF, `python-docx`, `openpyxl`, `python-pptx`, Tesseract OCR
- **Frontend**: React 19, Vite, Axios

## Architecture Overview

1. **Upload**: Authenticated users upload documents via `/api/documents/upload` to local disk or private Supabase Storage.
2. **Process**: `/api/documents/{id}/process` enqueues an RQ job (`app.workers.run_worker`) that extracts structured items, builds parent-child chunks, computes BGE embeddings, and stores chunks/vectors in PostgreSQL.
3. **Retrieve**: `/api/retrieval/query` and `/api/chat/sessions/{id}/messages` filter accessible document IDs, run dense (`pgvector`) + sparse (PostgreSQL FTS) retrieval, fuse with RRF, and rerank with the BGE cross-encoder.
4. **Answer & Cache**: Exact-match answers are served from Redis when valid; otherwise Gemini generates a grounded JSON response, citations are verified against retrieved chunks, and the result is cached.

## Local Setup

### Prerequisites

- Python 3.11+
- Node.js 20+
- PostgreSQL 16 with `pgvector` (or Docker / Supabase)
- Redis 7 (or Docker)
- System packages: `poppler-utils` and `tesseract-ocr` (macOS: `brew install poppler tesseract`)

### 1. Environment Configuration

```bash
cp .env.example .env
```

Set `DATABASE_URL`, `REDIS_URL`, `SECRET_KEY`, and `GEMINI_API_KEY` in `.env`.

### 2. Backend & Worker

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

cd backend
PYTHONPATH=. alembic upgrade head
cd ..

# Start API server
PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload

# Start RQ worker (in another terminal; on macOS add OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES)
PYTHONPATH=backend python -m app.workers.run_worker
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

### Docker Compose

```bash
docker compose up --build
```

## Supabase Configuration

To use Supabase PostgreSQL and private Supabase Storage, set the following in `.env`:

```env
DATABASE_URL=postgresql+psycopg://<user>:<password>@<host>:<port>/postgres?sslmode=require
SUPABASE_URL=https://<project-ref>.supabase.co
SUPABASE_SECRET_KEY=<service-role-or-secret-key>
SUPABASE_STORAGE_BUCKET=documents
```

Create a private bucket named `documents` (or your chosen `SUPABASE_STORAGE_BUCKET`) in Supabase Storage, then run:

```bash
cd backend && PYTHONPATH=. alembic upgrade head
```

## CLI Re-chunking & Re-extraction

```bash
# Re-chunk existing extracted content
PYTHONPATH=backend .venv/bin/python -m app.cli.rechunk

# Re-extract from local or Supabase Storage and re-chunk
PYTHONPATH=backend .venv/bin/python -m app.cli.rechunk --reextract
```

## Testing & Evaluation

### Backend Unit & API Tests

```bash
DATABASE_URL="sqlite:///:memory:" PYTHONPATH=backend .venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

### PostgreSQL & pgvector Integration Tests

```bash
TEST_DATABASE_URL="postgresql+psycopg://offscript_user:change_this_password@localhost:5433/offscript_db" \
  PYTHONPATH=backend .venv/bin/python -m unittest tests/test_pgvector_index.py tests/test_sparse_retrieval.py -v
```

### Frontend Build

```bash
cd frontend && npm run build
```

### Standalone Evaluation (Separate from CI)

```bash
PYTHONPATH=backend .venv/bin/python -m app.services.evaluation.runner
```
