"""Unit tests for ingestion pipeline reliability, compensation, and idempotency."""
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from sqlalchemy.exc import SQLAlchemyError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models import Chunk, Document, DocumentContent, DocumentProcessing
from app.services.document_processing.base import ExtractedItem, ProcessingError
from app.services.document_processing.pipeline import process_document
from app.workers.document_worker import recover_stale_jobs
from tests.test_pipeline_indexing import FakeClient, FakeDatabase, FakeEmbedder, FakeSession


class FakeCompensationIndex:
    def __init__(self):
        self.reindex_calls = []
        self.delete_calls = []

    def reindex_document_version(self, chunks, *, doc_id, doc_version):
        self.reindex_calls.append((doc_id, doc_version, len(chunks)))

    def delete_document_version(self, doc_id, doc_version):
        self.delete_calls.append((doc_id, doc_version))


class TestPipelineReliability(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self.temp_dir.name)
        self.fake_db = FakeDatabase()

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

    def _create_doc(self, content=b"Sample content text\n\nMore text"):
        doc_id = uuid.uuid4()
        stored_filename = f"{doc_id}.txt"
        file_path = self.storage_dir / stored_filename
        file_path.write_bytes(content)

        doc = Document(
            id=doc_id,
            owner_id=uuid.uuid4(),
            filename="sample.txt",
            stored_filename=stored_filename,
            file_type="txt",
            file_size=len(content),
            file_path=str(file_path),
            status="uploaded",
        )
        job = DocumentProcessing(
            document_id=doc_id,
            status="queued",
            started_at=None,
            completed_at=None,
        )
        self.fake_db.documents[doc_id] = doc
        self.fake_db.jobs[doc_id] = job
        return doc, job

    def test_chroma_compensation_on_db_commit_failure(self):
        """If db.commit() fails after Chroma indexing, compensation must delete vectors."""
        doc, job = self._create_doc()
        vector_index = FakeCompensationIndex()

        real_commit_txn = self.fake_db.commit_transaction

        def failing_commit(content, chunks):
            if self.fake_db.jobs[doc.id].status == "completed":
                raise SQLAlchemyError("PostgreSQL connection lost on final commit")
            real_commit_txn(content, chunks)

        self.fake_db.commit_transaction = failing_commit

        process_document(doc.id, vector_index=vector_index)

        # Vector reindex was attempted
        self.assertEqual(len(vector_index.reindex_calls), 1)
        # Compensation MUST have been called because commit failed!
        self.assertEqual(len(vector_index.delete_calls), 1)
        self.assertEqual(vector_index.delete_calls[0], (doc.id, 1))

        # Job must be marked as failed
        self.assertEqual(self.fake_db.jobs[doc.id].status, "failed")

    def test_chroma_reindex_failure_marks_job_failed(self):
        """If Chroma indexing raises an exception, the job is marked as failed and db not completed."""
        doc, job = self._create_doc()

        failing_index = MagicMock()
        failing_index.reindex_document_version.side_effect = RuntimeError("Chroma cluster unavailable")

        process_document(doc.id, vector_index=failing_index)
        self.assertEqual(self.fake_db.jobs[doc.id].status, "failed")
        self.assertIn("Chroma cluster unavailable", self.fake_db.jobs[doc.id].error_message)

    def test_extraction_failure_halts_pipeline_without_vector_index(self):
        """Extraction errors fail fast and never touch vector indexing."""
        doc, job = self._create_doc()
        vector_index = FakeCompensationIndex()

        with patch("app.services.document_processing.pipeline._extract") as mock_extract:
            mock_extract.side_effect = ProcessingError("Corrupt document cannot be parsed.")
            process_document(doc.id, vector_index=vector_index)

        self.assertEqual(self.fake_db.jobs[doc.id].status, "failed")
        self.assertEqual(len(vector_index.reindex_calls), 0)

    @patch("app.database.connection.SessionLocal")
    def test_stale_jobs_recovery_cleans_hung_processing(self, mock_session_local):
        """Stale jobs stuck in 'processing' past the timeout are safely marked as failed."""
        stuck_job = DocumentProcessing(
            document_id=uuid.uuid4(),
            status="processing",
            started_at=datetime.now(timezone.utc) - timedelta(minutes=30),
        )

        mock_session = MagicMock()
        mock_session.scalars.return_value.all.return_value = [stuck_job]
        mock_session_local.return_value.__enter__.return_value = mock_session

        recovered_count = recover_stale_jobs(timeout_seconds=900)
        self.assertEqual(recovered_count, 1)
        self.assertEqual(stuck_job.status, "failed")
        self.assertIn("timed out", stuck_job.error_message.lower())
        mock_session.commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
