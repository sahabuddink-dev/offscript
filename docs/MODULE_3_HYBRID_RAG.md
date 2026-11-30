# Module 3: Hybrid RAG Engine

## Status

Module 3 is in progress. Structure-aware chunk generation and persistence, BGE embedding generation, ChromaDB dense indexing, and PostgreSQL Full-Text Search (FTS) sparse retrieval are implemented. RRF fusion, cross-encoder reranking, dense similarity-query orchestration, final permission verification, and retrieval APIs are not implemented.

This document records the current state, the existing implementation relevant to Module 3, the gaps that still need to be built, and the exact sequence that should be followed when work begins.

## 1. Current repository state relevant to Module 3

### 1.1 Document processing output already exists

The active document-processing pipeline stores normalized, structured extracted elements in PostgreSQL.

Key implementation:
- [backend/app/services/document_processing/pipeline.py](../backend/app/services/document_processing/pipeline.py)
- [backend/app/services/document_processing/base.py](../backend/app/services/document_processing/base.py)
- [backend/app/models/processing.py](../backend/app/models/processing.py)

The processing pipeline performs the following:

1. Validates the stored original file path and format.
2. Selects the correct processor by document type.
3. Extracts document-specific structured items.
4. Normalizes each item into an `ExtractedItem` object.
5. Persists each item into `DocumentContent`.

The extracted item model is defined in [backend/app/services/document_processing/base.py](../backend/app/services/document_processing/base.py):

- `content_type`: type such as `paragraph`, `heading`, `table`, `row`, `worksheet`, `image_reference`, `ocr_text`, `chart_reference`, etc.
- `content`: a JSON object holding the content payload
- `source`: parser metadata and source coordinates
- `page_number`, `slide_number`, `sheet_name`, `cell_reference`: location metadata
- `content_order`: insertion order used when storing extracted items

The actual processors create structured outputs such as:
- text blocks from PDF pages
- tables with headers and rows
- worksheet metadata and row/cell structures for XLSX
- slide text and shapes for PPTX
- paragraph and heading entries for DOCX
- line-based text items for TXT

Examples:
- PDF extraction: [backend/app/services/document_processing/pdf.py](../backend/app/services/document_processing/pdf.py)
- DOCX extraction: [backend/app/services/document_processing/docx.py](../backend/app/services/document_processing/docx.py)
- XLSX extraction: [backend/app/services/document_processing/xlsx.py](../backend/app/services/document_processing/xlsx.py)
- PPTX extraction: [backend/app/services/document_processing/pptx.py](../backend/app/services/document_processing/pptx.py)
- TXT extraction: [backend/app/services/document_processing/txt.py](../backend/app/services/document_processing/txt.py)

### 1.2 Storage model used by the current pipeline

The persisted processing state is defined in [backend/app/models/processing.py](../backend/app/models/processing.py):

- `DocumentProcessing`
  - stores the processing job state for a document
  - status values include `queued`, `processing`, `completed`, `failed`, and `not_started` at the API layer
  - tracks `started_at`, `completed_at`, `updated_at`, and `error_message`

- `DocumentContent`
  - stores each extracted item for a document
  - includes `document_id`, `content_type`, `content`, `page_number`, `slide_number`, `sheet_name`, `cell_reference`, `content_order`, and `source`
  - uses PostgreSQL JSONB for content and source information
  - has an index on `(document_id, content_order)`

The actual write into PostgreSQL happens in [backend/app/services/document_processing/pipeline.py](../backend/app/services/document_processing/pipeline.py):

- it reads the queue status
- confirms the source document exists
- validates the file path and type
- calls the appropriate extractor
- deletes previous `DocumentContent` rows for that document
- inserts each extracted item in order
- marks the job as `completed`

This means the current source of truth is already PostgreSQL and the data is already normalized enough to be chunked for retrieval.

### 1.3 Chunk table and persistence

The Module 3 chunk model is defined in [backend/app/models/chunk.py](../backend/app/models/chunk.py) and registered through [backend/app/models/__init__.py](../backend/app/models/__init__.py). The app imports this model package before `Base.metadata.create_all`, so the `document_chunks` table is included in metadata.

The model includes the blueprint fields for document/version/owner identity, page range, section, content type, original text, contextual `embed_text`, token count, source element IDs, and `tsv`, plus a chunking strategy field. `tsv` remains unset because sparse search is out of scope for the chunking stage.

The persistence service reads existing `DocumentContent` entries in `content_order`, replaces rows for the selected document/version under a PostgreSQL document-row lock, adds the regenerated chunks, and flushes within the caller's transaction. The caller remains responsible for committing or rolling back that transaction. `Document` currently has no owner or version columns, so those values are explicit persistence inputs (version defaults to 1; owner defaults to null).

## 2. Existing implementation already relevant to Module 3

### 2.1 Project documentation states the future architecture

The project documentation already describes the intended future flow:

- [docs/ARCHITECTURE.md](./ARCHITECTURE.md)
- [docs/PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md)
- [docs/TECH_STACK.md](./TECH_STACK.md)

The architecture document explicitly states the planned Module 3 flow:

- retrieve relevant document content using lexical (BM25) and vector (ChromaDB) search
- then rerank candidates
- then return context for later generation steps

It also states that Modules 1 and 2 are implemented and that vector writes, retrieval, generation, and caching remain future-module work.

### 2.2 Existing service package skeletons exist

The following directories already exist under [backend/app/services](../backend/app/services):

- [backend/app/services/chunking](../backend/app/services/chunking)
- [backend/app/services/embeddings](../backend/app/services/embeddings)
- [backend/app/services/retrieval](../backend/app/services/retrieval)
- [backend/app/services/reranking](../backend/app/services/reranking)
- [backend/app/services/semantic_cache](../backend/app/services/semantic_cache)

Chunking and embeddings now have implementations and package exports. Retrieval, reranking, and semantic-cache packages remain placeholders.

This indicates the project already anticipates the Module 3 service boundaries, but none of the retrieval logic has been implemented.

### 2.3 Database and infrastructure configuration already supports the intended architecture

PostgreSQL configuration:
- [docker-compose.yml](../docker-compose.yml)
- [backend/app/database/connection.py](../backend/app/database/connection.py)

PostgreSQL is already configured as the source-of-truth metadata store and processing database. The current project uses:
- database name: `offscript_db`
- user: `offscript_user`
- port: `5433`
- `DATABASE_URL` environment variable

ChromaDB:
- configured in [docker-compose.yml](../docker-compose.yml)
- environment variables include `IS_PERSISTENT` and `PERSIST_DIRECTORY`
- port is configured via `CHROMA_PORT`
- it is intended for future vector storage

Redis:
- configured in [docker-compose.yml](../docker-compose.yml)
- Redis is intended for future caching and coordination
- it is not used by the current document management or processing modules

### 2.4 Dependency state for Module 3

The backend requirements in [backend/requirements.txt](../backend/requirements.txt) declare `sentence-transformers` and `chromadb`. Neither is installed in the current workspace interpreter. The remaining retrieval stack is not yet declared or installed.

Relevant installed packages include:
- PyMuPDF
- python-docx
- openpyxl
- python-pptx
- SQLAlchemy
- FastAPI
- PostgreSQL driver

Relevant missing retrieval libraries include:
- `redis`
- `faiss`
- `rank_bm25`
- `pgvector`
- `langchain` / `llama_index`

This is confirmed by the environment inspection performed in the workspace.

### 2.5 Retrieval logic status

PostgreSQL FTS sparse retrieval is implemented in [backend/app/services/retrieval/sparse.py](../backend/app/services/retrieval/sparse.py). It searches original chunk text, ranks with `ts_rank_cd`, joins documents to exclude deleted/missing documents, and requires the caller to supply the authorized document-ID scope. An empty scope fails closed.

The following retrieval capabilities are still missing:
- ChromaDB dense similarity-query orchestration
- RRF combination of lexical and vector results
- cross-encoder reranking
- an authoritative permission service and final permission recheck before returning context
- retrieval API and end-to-end retrieval orchestration

## 3. What is already implemented

The following Module 3 prerequisites are already in place:

1. Document metadata and document processing state are in PostgreSQL.
2. Structure-aware extracted content is already stored in `DocumentContent`.
3. The extraction pipeline yields content with structure metadata such as page, slide, sheet, and cell references.
4. An app-level architecture is already prepared to integrate vector storage, retrieval, and reranking.
5. ChromaDB and Redis are configured in Docker Compose.
6. The project documentation already defines the intended future hybrid retrieval architecture.
7. Service package boundaries exist for chunking, embeddings, retrieval, and reranking.

## 4. What is partially implemented

The repository has working foundations for chunking, embeddings, dense indexing, and sparse retrieval, with end-to-end hybrid retrieval still incomplete.

Implemented:
- structure-aware chunk generation from existing `DocumentContent`
- chunk model registration and PostgreSQL persistence, replacing only the selected document version
- tests for blueprint fields, provenance, page ranges, section boundaries, and idempotent replacement

Partially present:
- package structure under the service namespaces for retrieval and reranking
- documentation describing planned retrieval architecture
- infrastructure for PostgreSQL, ChromaDB, and Redis

Implemented:
- BGE embedding generation from chunk `embed_text` with batching, normalized vectors, query instruction handling, and model/version metadata
- ChromaDB vector indexing with model/version-specific collections, chunk-ID upserts, document-version deletion, and stale-record cleanup on reindex

Not yet implemented:
- dense similarity retrieval with ChromaDB
- RRF combination logic
- reranking
- authoritative permission verification and retrieval responses

## 5. What is missing for Module 3

The following is missing before Module 3 can be considered implemented:

### 5.1 Chunking layer

The initial structure-aware chunking and persistence layer exists. It still needs fuller validation against production document samples and refinement of format-specific slide/spreadsheet behavior. The chunking layer must:

- consume normalized extracted items from `DocumentContent`
- retain source element IDs and page ranges; parser-specific source metadata and exact sheet/cell coordinates remain on the linked `DocumentContent` rows
- split long content into semantic chunks without losing structure
- attach document metadata and provenance to each chunk

### 5.2 Embedding layer

The BGE embedder is implemented in [backend/app/services/embeddings/bge.py](../backend/app/services/embeddings/bge.py). It lazy-loads `sentence-transformers`, embeds `Chunk.embed_text` without passage prefixes, prefixes queries with BGE's retrieval instruction, normalizes vectors, and returns model name/version metadata.

### 5.3 Dense vector index layer

The indexing service is implemented in [backend/app/services/vector_index/chroma.py](../backend/app/services/vector_index/chroma.py). It stores vectors and approved retrieval metadata only; original chunk text remains in PostgreSQL. Collection identities include embedding model and version. Similarity query execution is not implemented here.

### 5.4 Sparse lexical retrieval layer

Sparse retrieval is implemented in [backend/app/services/retrieval/sparse.py](../backend/app/services/retrieval/sparse.py), with its public export in [backend/app/services/retrieval/__init__.py](../backend/app/services/retrieval/__init__.py). It uses PostgreSQL `websearch_to_tsquery('english', ...)` and `ts_rank_cd` against `Chunk.text`, filters by caller-provided authorized document IDs, excludes documents whose status is `deleted`, and returns ranked chunk IDs, scores, and citation metadata.

The GIN expression index on `to_tsvector('english', text)` is declared in the Chunk model and an idempotent SQL migration is provided at [backend/migrations/001_document_chunks_text_fts.sql](../backend/migrations/001_document_chunks_text_fts.sql). Apply this migration to existing databases; `Base.metadata.create_all()` does not update indexes on existing tables. The current repository does not provide a permission service, so callers must obtain `allowed_document_ids` from the existing authorization boundary; the FTS service itself fails closed for an empty list.

### 5.5 Fusion and reranking

The project does not yet contain:
- RRF result fusion logic
- cross-encoder reranking components
- final candidate ordering and context selection logic

### 5.6 Retrieval API and permission gating

The project does not yet contain:
- a retrieval API contract
- a query endpoint for passing user questions and filters
- permission verification before returning context
- response shaping and citation preparation

## 6. Exact files and components that need to be created or modified

These are the future implementation targets for Module 3, based on the approved blueprint and the current project layout.

### 6.1 Create new service modules

Planned new components:
- [backend/app/services/chunking](../backend/app/services/chunking) — structure-aware chunking logic
- [backend/app/services/embeddings](../backend/app/services/embeddings) — BGE embedding generation (implemented)
- [backend/app/services/vector_index](../backend/app/services/vector_index) — ChromaDB dense indexing (implemented)
- [backend/app/services/retrieval](../backend/app/services/retrieval) — hybrid retrieval orchestration
- [backend/app/services/reranking](../backend/app/services/reranking) — cross-encoder reranking logic

The retrieval directory contains PostgreSQL sparse search; hybrid orchestration and the reranking directory remain to be implemented.

### 6.2 Create or extend API modules

Likely additions or expansions:
- [backend/app/api](../backend/app/api) — new retrieval endpoints or extension of existing document APIs
- [backend/app/schemas](../backend/app/schemas) — retrieval request/response models

Possible future API route shape:
- query endpoint for hybrid retrieval
- document-context endpoint for selected chunks
- permission/authorization checks before returning results

### 6.3 Extend the database model layer

The current `DocumentContent` model is already good for source content storage. Module 3 will likely require additional models beyond the current schema, such as:

- chunk records keyed to document and extracted element
- retrieval job or index metadata models
- optional versioning or document access metadata

This work must be planned carefully because the project currently forbids schema modifications during the current implementation phase.

### 6.4 Modify configuration and infrastructure files

Potential future changes include:
- [docker-compose.yml](../docker-compose.yml) — add or confirm services and ports required for ChromaDB, Redis, and any new retrieval-dependent services
- [backend/app/database/connection.py](../backend/app/database/connection.py) — support additional retrieval configuration if needed
- [.env.example](../.env.example) — add retrieval/vector settings if required by the future implementation

## 7. Implementation sequence following the approved blueprint

The implementation should proceed in the following order.

### Phase 1: Foundation from existing extracted content

1. Confirm the canonical source of truth remains PostgreSQL.
2. Read the normalized `DocumentContent` rows from the database.
3. Preserve source metadata and location context for every extracted item.
4. Define a chunk record schema based on extracted element semantics rather than raw document bytes.

### Phase 2: Structure-aware chunking

1. [x] Create chunking logic that operates on `DocumentContent` entries.
2. Keep table rows, paragraphs, headings, worksheet rows, and other structured blocks intact where possible.
3. Merge small adjacent text items when necessary to build valid retrieval chunks.
4. [x] Store chunk metadata including document ID/version, owner, source element IDs, page range, section/content type, strategy, and original/contextual text.
5. [x] Preserve source element IDs so downstream retrieval can resolve citations to `DocumentContent`.
6. [x] Replace existing chunks for the same document version transactionally to make reprocessing idempotent.

### Phase 3: PostgreSQL full-text sparse retrieval

1. [x] Add a GIN expression index for PostgreSQL FTS over original chunk text.
2. [x] Build lexical candidate search with `websearch_to_tsquery` and `ts_rank_cd`.
3. [x] Filter by caller-provided authorized document IDs and exclude deleted documents.
4. [x] Return ranked chunk identifiers, relevance scores, and citation metadata from PostgreSQL.

### Phase 4: BGE embeddings and ChromaDB dense indexing/retrieval

1. [x] Add BGE embedding generation from chunk `embed_text`; query inputs use the BGE retrieval instruction.
2. [x] Create model/version-specific ChromaDB collections.
3. [x] Store embeddings keyed to chunk identity and document ID, including only the approved metadata.
4. [ ] Use ChromaDB similarity search for top-k dense candidates as a retrieval service.

### Phase 5: Hybrid fusion and reranking

1. Combine sparse and dense candidate sets using Reciprocal Rank Fusion (RRF).
2. Deduplicate duplicates and merge document/chunk identities.
3. Apply cross-encoder reranking to the merged candidate list.
4. Select the final context window for generation.

### Phase 6: Final permission verification before context return

1. Verify that the user/session has permission to access the relevant document and chunk set.
2. Filter out unauthorized results before returning context.
3. Only then return the final context payload to the caller or downstream generation workflow.

### Phase 7: Tests and validation

1. Add unit tests for chunking and metadata preservation.
2. Add retrieval tests for sparse, dense, and hybrid retrieval behavior.
3. Add reranking tests and permission filtering tests.
4. Validate exact acceptance requirements before moving beyond Module 3.

## 8. Dependencies required for Module 3

The following dependencies are required for a correct implementation of the approved blueprint:

### Core retrieval dependencies
- `sentence-transformers` for BGE embedding runtime (declared and installed in the project virtual environment)
- ChromaDB client/runtime (declared and installed in the project virtual environment)
- PostgreSQL full-text support (built into PostgreSQL; query/index implementation is present)
- Redis is not required for the initial Module 3 implementation unless used later for caching

### Retrieval and ranking dependencies
- cross-encoder reranker library
- candidate fusion logic implemented in code
- any required tokenization or text normalization package needed for chunk preprocessing

### Existing project dependencies already installed
- FastAPI
- SQLAlchemy
- PostgreSQL driver
- Python document processing libraries for extraction

### Dependencies not currently present in the project
The project virtual environment has `sentence-transformers` and ChromaDB installed, and the actual BGE model was loaded successfully. Reranking dependencies are not yet declared or installed. The PostgreSQL FTS integration test requires `TEST_DATABASE_URL` and was skipped in this environment because PostgreSQL was unavailable.

## 9. Acceptance tests for Module 3

The following acceptance tests should be used when Module 3 is implemented.

### 9.1 Chunking acceptance tests

- A PDF with paragraphs and tables produces chunk records that preserve page and table structure.
- A DOCX file produces heading and paragraph chunks with parser metadata.
- A spreadsheet produces worksheet and row/cell-aware chunks without losing cell references.
- Long extracted content is segmented into multiple chunks with deterministic ordering.
- Chunk provenance retains document ID and source metadata.

### 9.2 Sparse retrieval acceptance tests

- Text matching on document keywords returns relevant chunks using PostgreSQL FTS or equivalent sparse retrieval.
- Unmatched terms return low or empty relevance scores.
- Large document sets produce stable ranking by textual relevance.

### 9.3 Dense retrieval acceptance tests

- BGE embeddings create vector representations for chunks.
- ChromaDB similarity queries return semantically related results for paraphrased questions.
- Dense retrieval respects document and chunk IDs in metadata.
- Collection creation and metadata indexing are idempotent or safely recreated.

### 9.4 Hybrid retrieval acceptance tests

- Sparse and dense candidate lists are both used.
- RRF merges them without duplicate-result loss.
- A query that matches both lexical and semantic signals returns the best combined result ordering.
- The retrieval result includes enough metadata to trace the chunk back to the original extracted element and source document.

### 9.5 Reranking acceptance tests

- A cross-encoder reranker reorders candidates based on deeper relevance.
- Top candidate ordering is more accurate than raw vector or sparse ranking alone.
- Reranking does not discard valid candidates with lower raw scores if they are still relevant.

### 9.6 Permission verification acceptance tests

- A user without access to a protected document cannot retrieve or view its chunks.
- Final context emission blocks unauthorized access even if a search result is relevant.
- Permission failures happen before final response generation is allowed.

### 9.7 Integration acceptance tests

- A query against a populated document set returns context from the correct documents only.
- The hybrid retrieval ranks context based on both textual and semantic relevance.
- Final returned context is consistent, deduplicated, and includes source references.

## 10. Existing state summary

As of the current repository state:

- Module 1 is implemented and verified.
- Module 2 is implemented and stores extracted content in PostgreSQL.
- The project has the correct data foundation for Module 3.
- Structure-aware chunk generation and persistence are implemented and covered by focused unit tests.
- BGE embedding generation was verified with the actual `BAAI/bge-base-en-v1.5` model: embeddings had 768 dimensions and were normalized.
- Real Chroma upsert, similarity query, document-version deletion, and model-version collection isolation passed against an isolated temporary Chroma server. The configured Docker-backed service was not verified because Docker was unavailable.
- PostgreSQL FTS sparse retrieval and its GIN expression index are implemented. Unit tests pass; the real PostgreSQL integration test was skipped because PostgreSQL was unavailable.
- RRF, reranking, dense retrieval orchestration, authoritative permission checks, and retrieval APIs remain unimplemented.
- `sentence-transformers` and ChromaDB are installed; reranking dependencies are not yet declared or installed.
- A manual SQL migration is provided for applying the FTS index to existing databases; no migration framework or live PostgreSQL validation was available.

## 11. Exact first implementation task for Module 3

The first implementation task has been completed:

Create and persist structure-aware chunks from existing `DocumentContent` records while preserving document/version/owner metadata, page ranges, original text, strategy, and source element IDs.

The next task is ChromaDB dense similarity retrieval, followed by RRF, cross-encoder reranking, and final permission verification before context is returned.

The chunking/persistence task was the correct first step because:

1. All later retrieval stages depend on a consistent chunk schema.
2. PostgreSQL is already the source of truth.
3. The current system already stores structured extracted elements and metadata.
4. The repository already has the relevant service directories prepared for this step.
5. It follows the approved blueprint and does not require reworking Module 1 or Module 2.

The chunking/persistence foundation is complete before embedding, ChromaDB indexing, or hybrid retrieval is introduced.

## 12. Implementation guardrails for the next work item

The following restrictions remain in force for the actual Module 3 implementation phase:

- Do not modify existing application code outside the Module 3 scope.
- Do not install additional dependencies without need.
- Apply the provided FTS migration to existing databases before relying on its index.
- Do not redevelop or rebuild Module 1 or Module 2.
- Keep PostgreSQL as the source of truth for document and extracted-content metadata.
- Use the approved blueprint: structure-aware chunking, BGE embeddings, ChromaDB dense indexing, PostgreSQL FTS sparse retrieval, RRF fusion, cross-encoder reranking, and permission verification before returning context.

This document tracks Module 3's evolving implementation state; it does not claim the retrieval pipeline is complete.
