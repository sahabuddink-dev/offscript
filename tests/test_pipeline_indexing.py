import math
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from sqlalchemy.sql.dml import Delete
from sqlalchemy.sql.selectable import Select

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models import Chunk, Document, DocumentContent, DocumentProcessing
from app.services.chunking.chunker import chunk_document_content
from app.services.document_processing.base import ProcessingError
from app.services.document_processing.pipeline import process_document
from app.services.embeddings.bge import ChunkEmbedding, EmbeddingVector


class FakeEmbedder:
    def __init__(self, *, model_name="BAAI/bge-base-en-v1.5", model_version="v1.5"):
        self.model_name = model_name
        self.model_version = model_version
        self.calls = []

    def embed_chunks(self, chunks):
        self.calls.append([chunk.id for chunk in chunks])
        return [
            ChunkEmbedding(
                chunk_id=chunk.id,
                embedding=EmbeddingVector(
                    vector=[0.1 * i, 0.2 * i],
                    model_name=self.model_name,
                    model_version=self.model_version,
                    dimension=2,
                ),
            )
            for i, chunk in enumerate(chunks, 1)
        ]


class FakeCollection:
    def __init__(self):
        self.records = {}
        self.upsert_calls = []
        self.delete_calls = []

    def count(self):
        return len(self.records)

    def upsert(self, *, ids, embeddings, metadatas):
        self.upsert_calls.append(
            {"ids": ids, "embeddings": embeddings, "metadatas": metadatas}
        )
        for chunk_id, embedding, metadata in zip(ids, embeddings, metadatas, strict=True):
            self.records[chunk_id] = {"embedding": embedding, "metadata": metadata}

    def delete(self, *, ids=None, where=None):
        self.delete_calls.append({"ids": ids, "where": where})
        if ids is not None:
            for chunk_id in ids:
                self.records.pop(chunk_id, None)
            return
        if where:
            for chunk_id, record in list(self.records.items()):
                if self._matches(record["metadata"], where):
                    del self.records[chunk_id]

    def get(self, *, where, include):
        return {
            "ids": [
                chunk_id
                for chunk_id, record in self.records.items()
                if self._matches(record["metadata"], where)
            ]
        }

    @staticmethod
    def _matches(metadata, where):
        if not where:
            return True
        for key, condition in where.items():
            if key == "$and":
                if not all(FakeCollection._matches(metadata, cond) for cond in condition):
                    return False
            elif isinstance(condition, dict):
                val = metadata.get(key)
                if "$in" in condition and val not in condition["$in"]:
                    return False
            else:
                if metadata.get(key) != condition:
                    return False
        return True


class FakeClient:
    def __init__(self):
        self.collections = {}

    def get_or_create_collection(self, *, name, metadata):
        if name not in self.collections:
            self.collections[name] = FakeCollection()
        return self.collections[name]

    def get_collection(self, *, name):
        if name not in self.collections:
            raise ValueError(f"Collection {name} does not exist.")
        return self.collections[name]


class FakeQueryResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class FakeExecutionResult:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class FakeDatabase:
    def __init__(self):
        self.documents: dict[uuid.UUID, Document] = {}
        self.jobs: dict[uuid.UUID, DocumentProcessing] = {}
        self.content: dict[uuid.UUID, list[DocumentContent]] = {}
        self.chunks: dict[tuple[uuid.UUID, int], list[Chunk]] = {}
        self.committed_content: dict[uuid.UUID, list[DocumentContent]] = {}
        self.committed_chunks: dict[tuple[uuid.UUID, int], list[Chunk]] = {}

    def commit_transaction(self, pending_content, pending_chunks):
        self.committed_content = {
            doc_id: list(items) for doc_id, items in pending_content.items()
        }
        self.committed_chunks = {
            key: list(items) for key, items in pending_chunks.items()
        }
        self.content = {doc_id: list(items) for doc_id, items in self.committed_content.items()}
        self.chunks = {key: list(items) for key, items in self.committed_chunks.items()}

    def rollback_transaction(self):
        self.content = {doc_id: list(items) for doc_id, items in self.committed_content.items()}
        self.chunks = {key: list(items) for key, items in self.committed_chunks.items()}


class FakeSession:
    def __init__(self, fake_db: FakeDatabase):
        self.db = fake_db
        self.pending_content = {
            doc_id: list(items) for doc_id, items in fake_db.content.items()
        }
        self.pending_chunks = {
            key: list(items) for key, items in fake_db.chunks.items()
        }
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None or not self.committed:
            self.db.rollback_transaction()
        return False

    def get(self, model, value):
        name = getattr(model, "__name__", str(model))
        if name == "Document":
            return self.db.documents.get(value)
        if name == "DocumentProcessing":
            return self.db.jobs.get(value)
        return None

    def execute(self, statement):
        if isinstance(statement, Delete):
            target_table = statement.table.name
            params = statement.compile().params
            if target_table == "document_content":
                doc_id = next(v for k, v in params.items() if k.startswith("document_id"))
                self.pending_content[doc_id] = []
            elif target_table == "document_chunks":
                doc_id = next(v for k, v in params.items() if k.startswith("doc_id"))
                doc_version = next(v for k, v in params.items() if k.startswith("doc_version"))
                self.pending_chunks[(doc_id, doc_version)] = []
            return FakeExecutionResult(None)
        if isinstance(statement, Select):
            params = statement.compile().params
            doc_id = next((v for k, v in params.items() if k.startswith("id_")), None)
            doc = self.db.documents.get(doc_id) if doc_id else None
            return FakeExecutionResult(doc)
        return FakeExecutionResult(None)

    def scalars(self, statement):
        params = statement.compile().params
        doc_id = next(v for k, v in params.items() if k.startswith("document_id"))
        items = self.pending_content.get(doc_id, [])
        return FakeQueryResult(sorted(items, key=lambda x: getattr(x, "content_order", 0)))

    def add(self, item):
        if getattr(item, "id", None) is None:
            item.id = uuid.uuid4()
        if isinstance(item, DocumentContent):
            self.pending_content.setdefault(item.document_id, []).append(item)

    def add_all(self, items):
        for item in items:
            if getattr(item, "id", None) is None:
                item.id = uuid.uuid4()
            key = (item.doc_id, item.doc_version)
            self.pending_chunks.setdefault(key, []).append(item)

    def flush(self):
        self.db.content = {k: list(v) for k, v in self.pending_content.items()}
        self.db.chunks = {k: list(v) for k, v in self.pending_chunks.items()}

    def commit(self):
        self.committed = True
        self.db.commit_transaction(self.pending_content, self.pending_chunks)


class FakeVectorIndex:
    def __init__(self, embedder):
        self.embedder = embedder
        self.records = {}

    def delete_document_version(self, doc_id, doc_version):
        stale = [
            cid for cid, rec in self.records.items()
            if rec["metadata"]["doc_id"] == str(doc_id) and rec["metadata"]["doc_version"] == doc_version
        ]
        for cid in stale:
            del self.records[cid]

    def reindex_document_version(self, chunks, *, doc_id, doc_version):
        indexable = [
            c for c in chunks
            if not getattr(c, "is_parent", False) and (c.embed_text or "").strip()
        ]
        self.delete_document_version(doc_id, doc_version)
        if not indexable:
            return 0
        embedded = self.embedder.embed_chunks(indexable)
        for chunk, emb in zip(indexable, embedded):
            chunk.embedding = emb.embedding.vector
            chunk.embedding_model = emb.embedding.model_name
            chunk.embedding_model_version = emb.embedding.model_version
            meta = {
                "doc_id": str(chunk.doc_id),
                "doc_version": chunk.doc_version,
                "content_type": chunk.content_type,
            }
            if chunk.owner_id is not None:
                meta["owner_id"] = str(chunk.owner_id)
            self.records[str(chunk.id)] = {
                "embedding": emb.embedding.vector,
                "metadata": meta,
            }
        return len(indexable)


class AutomatedIngestionToIndexPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self.temp_dir.name)
        self.fake_db = FakeDatabase()
        self.fake_embedder = FakeEmbedder()
        self.vector_index = FakeVectorIndex(embedder=self.fake_embedder)

        self.storage_patcher = patch(
            "app.services.document_processing.pipeline.STORAGE_DIR",
            self.storage_dir,
        )
        self.session_patcher = patch(
            "app.services.document_processing.pipeline.SessionLocal",
            side_effect=lambda: FakeSession(self.fake_db),
        )
        self.storage_patcher.start()
        self.session_patcher.start()

    def tearDown(self):
        self.session_patcher.stop()
        self.storage_patcher.stop()
        self.temp_dir.cleanup()

    def _create_document(
        self,
        filename: str = "sample.txt",
        content: str = "First paragraph of sample text.\n\nSecond paragraph of sample text.",
        status: str = "queued",
        doc_version: int = 1,
        owner_id: uuid.UUID | None = None,
    ) -> tuple[Document, DocumentProcessing]:
        doc_id = uuid.uuid4()
        stored_filename = f"{doc_id}_{filename}"
        file_path = self.storage_dir / stored_filename
        file_path.write_text(content, encoding="utf-8")

        document = Document(
            id=doc_id,
            filename=filename,
            stored_filename=stored_filename,
            file_type="txt",
            file_size=len(content.encode("utf-8")),
            file_path=str(file_path.resolve()),
            status="uploaded",
        )
        if owner_id is not None:
            document.owner_id = owner_id
        if doc_version != 1:
            document.version = doc_version

        job = DocumentProcessing(
            document_id=doc_id,
            status=status,
            started_at=None,
            completed_at=None,
            error_message=None,
        )

        self.fake_db.documents[doc_id] = document
        self.fake_db.jobs[doc_id] = job
        return document, job

    def test_successful_pipeline_indexes_chunks_and_vectors(self):
        owner_id = uuid.uuid4()
        # 500 words to create 2 distinct chunks under structure-aware chunking
        content_text = " ".join(["alpha"] * 250) + "\n\n" + " ".join(["beta"] * 250)
        document, job = self._create_document(
            filename="document.txt",
            content=content_text,
            owner_id=owner_id,
            doc_version=1,
        )

        process_document(
            document.id,
            vector_index=self.vector_index,
            owner_id=owner_id,
            doc_version=1,
        )

        # 1. Processing job status is completed
        self.assertEqual(job.status, "completed")
        self.assertIsNone(job.error_message)
        self.assertIsNotNone(job.started_at)
        self.assertIsNotNone(job.completed_at)

        # 2. Extracted content saved in PostgreSQL (source of truth)
        saved_content = self.fake_db.content.get(document.id, [])
        self.assertEqual(len(saved_content), 2)

        # 3. Chunks saved in PostgreSQL with structure and citation metadata
        saved_chunks = self.fake_db.chunks.get((document.id, 1), [])
        child_chunks = [c for c in saved_chunks if not getattr(c, "is_parent", False)]
        self.assertGreaterEqual(len(child_chunks), 2)
        for chunk in child_chunks:
            self.assertEqual(chunk.doc_id, document.id)
            self.assertEqual(chunk.doc_version, 1)
            self.assertEqual(chunk.owner_id, owner_id)
            self.assertEqual(chunk.content_type, "paragraph")
            self.assertTrue(chunk.text)
            self.assertTrue(chunk.embed_text)

        # 4. Vectors indexed (child chunks only)
        self.assertEqual(len(self.vector_index.records), len(child_chunks))
        for chunk in child_chunks:
            chunk_str_id = str(chunk.id)
            self.assertIn(chunk_str_id, self.vector_index.records)
            vec_record = self.vector_index.records[chunk_str_id]

            # Vector was generated by embedder
            self.assertEqual(len(vec_record["embedding"]), 2)

            # Metadata preserved without chunk text
            meta = vec_record["metadata"]
            self.assertEqual(meta["doc_id"], str(document.id))
            self.assertEqual(meta["doc_version"], 1)
            self.assertEqual(meta["owner_id"], str(owner_id))
            self.assertEqual(meta["content_type"], "paragraph")
            self.assertNotIn("text", meta)

    def test_extraction_failure_sets_failed_status_and_skips_indexing(self):
        doc_id = uuid.uuid4()
        stored_filename = f"{doc_id}_corrupted.pdf"
        file_path = self.storage_dir / stored_filename
        file_path.write_bytes(b"not a valid pdf content")

        document = Document(
            id=doc_id,
            filename="corrupted.pdf",
            stored_filename=stored_filename,
            file_type="pdf",
            file_size=23,
            file_path=str(file_path.resolve()),
            status="uploaded",
        )
        job = DocumentProcessing(
            document_id=doc_id,
            status="queued",
            started_at=None,
            completed_at=None,
            error_message=None,
        )
        self.fake_db.documents[doc_id] = document
        self.fake_db.jobs[doc_id] = job

        process_document(doc_id, vector_index=self.vector_index)

        # Job must be marked as failed
        self.assertEqual(job.status, "failed")
        self.assertTrue(job.error_message)
        self.assertIsNotNone(job.completed_at)

        # No content or chunks should have been persisted
        self.assertEqual(len(self.fake_db.content.get(doc_id, [])), 0)
        self.assertEqual(len(self.fake_db.chunks.get((doc_id, 1), [])), 0)

        # Chroma collection must remain empty
        self.assertEqual(len(self.vector_index.records), 0)

    def test_indexing_failure_sets_failed_status_and_rolls_back(self):
        document, job = self._create_document(
            filename="doc_fail.txt",
            content="This content will fail vector indexing.",
        )

        class FailingVectorIndex:
            def reindex_document_version(self, chunks, *, doc_id, doc_version):
                raise RuntimeError("ChromaDB connection refused: 503 Service Unavailable")

        process_document(document.id, vector_index=FailingVectorIndex())

        # Job must be marked as failed and never as completed
        self.assertEqual(job.status, "failed")
        self.assertIn("ChromaDB connection refused", job.error_message)
        self.assertIsNotNone(job.completed_at)

        # PostgreSQL changes rolled back: no orphan chunks or content committed
        self.assertEqual(len(self.fake_db.committed_content.get(document.id, [])), 0)
        self.assertEqual(len(self.fake_db.committed_chunks.get((document.id, 1), [])), 0)

    def test_idempotent_reprocessing_cleans_stale_records(self):
        # 1. Initial processing: 800 words -> 3 chunks and 3 vectors
        initial_content = " ".join([f"word{i}" for i in range(800)])
        document, job = self._create_document(
            filename="reprocess.txt",
            content=initial_content,
        )
        process_document(document.id, vector_index=self.vector_index)

        self.assertEqual(job.status, "completed")
        self.assertEqual(len(self.fake_db.content[document.id]), 1)
        old_children = [
            c for c in self.fake_db.chunks[(document.id, 1)] if not getattr(c, "is_parent", False)
        ]
        self.assertGreaterEqual(len(old_children), 3)

        self.assertEqual(len(self.vector_index.records), len(old_children))
        old_chunk_ids = {str(c.id) for c in old_children}
        self.assertEqual(set(self.vector_index.records.keys()), old_chunk_ids)

        # 2. Update document content to only 50 words (1 chunk) and reprocess
        file_path = Path(document.file_path)
        file_path.write_text("Only one single short updated paragraph with fifty words.", encoding="utf-8")
        document.file_size = len(file_path.read_bytes())

        # Reset job to queued for reprocessing (or pass force=True)
        job.status = "queued"
        job.error_message = None
        job.completed_at = None

        process_document(document.id, vector_index=self.vector_index)

        self.assertEqual(job.status, "completed")

        # In PostgreSQL: only the 1 new child chunk exists (no duplicates or stale chunks)
        saved_chunks = self.fake_db.chunks[(document.id, 1)]
        new_children = [c for c in saved_chunks if not getattr(c, "is_parent", False)]
        self.assertEqual(len(new_children), 1)
        new_chunk_id = str(new_children[0].id)
        self.assertNotIn(new_chunk_id, old_chunk_ids)

        # Exactly 1 vector exists; all old/stale vectors were removed!
        self.assertEqual(len(self.vector_index.records), 1)
        self.assertIn(new_chunk_id, self.vector_index.records)
        for old_id in old_chunk_ids:
            self.assertNotIn(old_id, self.vector_index.records)

    def test_empty_document_produces_no_chunks_and_cleans_index(self):
        document, job = self._create_document(
            filename="empty.txt",
            content="",
        )
        process_document(document.id, vector_index=self.vector_index)

        self.assertEqual(job.status, "completed")
        self.assertEqual(len(self.fake_db.content.get(document.id, [])), 0)
        self.assertEqual(len(self.fake_db.chunks.get((document.id, 1), [])), 0)

        self.assertEqual(len(self.vector_index.records), 0)

    def test_metadata_preservation_and_custom_version(self):
        owner_id = uuid.uuid4()
        document, job = self._create_document(
            filename="versioned.txt",
            content="Version 2 content paragraph.",
            doc_version=2,
            owner_id=owner_id,
        )

        process_document(
            document.id,
            vector_index=self.vector_index,
            doc_version=2,
            owner_id=owner_id,
        )

        self.assertEqual(job.status, "completed")
        chunks = [
            c for c in self.fake_db.chunks.get((document.id, 2), [])
            if not getattr(c, "is_parent", False)
        ]
        self.assertGreaterEqual(len(chunks), 1)

        for chunk in chunks:
            self.assertEqual(chunk.doc_version, 2)
            self.assertEqual(chunk.owner_id, owner_id)
            vec_meta = self.vector_index.records[str(chunk.id)]["metadata"]
            self.assertEqual(vec_meta["doc_version"], 2)
            self.assertEqual(vec_meta["owner_id"], str(owner_id))
            self.assertEqual(vec_meta["doc_id"], str(document.id))

    def test_unsupported_file_type_fails_and_skips_indexing(self):
        doc_id = uuid.uuid4()
        stored_filename = f"{doc_id}_file.unknown"
        file_path = self.storage_dir / stored_filename
        file_path.write_bytes(b"data")

        document = Document(
            id=doc_id,
            filename="file.unknown",
            stored_filename=stored_filename,
            file_type="unknown",
            file_size=4,
            file_path=str(file_path.resolve()),
            status="uploaded",
        )
        job = DocumentProcessing(
            document_id=doc_id,
            status="queued",
            started_at=None,
            completed_at=None,
            error_message=None,
        )
        self.fake_db.documents[doc_id] = document
        self.fake_db.jobs[doc_id] = job

        process_document(doc_id, vector_index=self.vector_index)

        self.assertEqual(job.status, "failed")
        self.assertIn("Unsupported document format", job.error_message)
        self.assertEqual(len(self.fake_db.content.get(doc_id, [])), 0)
        self.assertEqual(len(self.fake_db.chunks.get((doc_id, 1), [])), 0)

    def test_missing_file_on_disk_fails_and_skips_indexing(self):
        doc_id = uuid.uuid4()
        stored_filename = f"{doc_id}_missing.txt"
        file_path = self.storage_dir / stored_filename  # does not exist

        document = Document(
            id=doc_id,
            filename="missing.txt",
            stored_filename=stored_filename,
            file_type="txt",
            file_size=10,
            file_path=str(file_path.resolve()),
            status="uploaded",
        )
        job = DocumentProcessing(
            document_id=doc_id,
            status="queued",
            started_at=None,
            completed_at=None,
            error_message=None,
        )
        self.fake_db.documents[doc_id] = document
        self.fake_db.jobs[doc_id] = job

        process_document(doc_id, vector_index=self.vector_index)

        self.assertEqual(job.status, "failed")
        self.assertIn("missing", job.error_message.lower())
        self.assertEqual(len(self.fake_db.content.get(doc_id, [])), 0)
        self.assertEqual(len(self.fake_db.chunks.get((doc_id, 1), [])), 0)

    def test_non_queued_job_is_skipped_without_force(self):
        document, job = self._create_document(
            filename="skip.txt",
            content="Do not process this yet.",
            status="processing",
        )
        process_document(document.id, vector_index=self.vector_index, force=False)

        # Status should remain unchanged and indexing was skipped
        self.assertEqual(job.status, "processing")
        self.assertIsNone(job.completed_at)
        self.assertEqual(len(self.fake_db.content.get(document.id, [])), 0)
        self.assertEqual(len(self.fake_db.chunks.get((document.id, 1), [])), 0)


if __name__ == "__main__":
    unittest.main()
