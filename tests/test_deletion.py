"""Unit tests for ChromaDB deletion consistency, safe failure handling, and reconciliation."""
import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.deps import get_current_user
from app.database.connection import get_db
from app.main import app
from app.models.document import Document
from app.models.user import User
from app.services.vector_index.reconciliation import reconcile_orphaned_vectors


class FakeDeletionDB:
    def __init__(self, document=None):
        self.doc = document
        self.deleted = False
        self.committed = False
        self.rolled_back = False

    def get(self, model, ident):
        if model == Document:
            if self.doc and self.doc.id == ident and not self.deleted:
                return self.doc
        return None

    def delete(self, instance):
        if instance == self.doc:
            self.deleted = True

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True
        self.deleted = False


class TestDocumentDeletionConsistency(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self.temp_dir.name)
        self.storage_patcher = patch("app.api.document.STORAGE_DIR", self.storage_dir)
        self.storage_patcher.start()

        self.owner = User(
            id=uuid.uuid4(),
            email="owner@example.com",
            username="owner",
            hashed_password="pw",
            is_active=True,
            is_superuser=False,
        )
        self.stranger = User(
            id=uuid.uuid4(),
            email="stranger@example.com",
            username="stranger",
            hashed_password="pw",
            is_active=True,
            is_superuser=False,
        )

        self.doc_id = uuid.uuid4()
        self.stored_name = f"{self.doc_id}.pdf"
        self.file_path = self.storage_dir / self.stored_name
        self.file_path.write_bytes(b"%PDF-1.4 test document content")

        self.doc = Document(
            id=self.doc_id,
            owner_id=self.owner.id,
            filename="report.pdf",
            stored_filename=self.stored_name,
            file_type="pdf",
            file_size=len(b"%PDF-1.4 test document content"),
            file_path=str(self.file_path),
            status="completed",
        )

        self.fake_db = FakeDeletionDB(self.doc)
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        self.storage_patcher.stop()
        self.temp_dir.cleanup()

    def test_successful_deletion_removes_vectors_db_and_file(self):
        """Successful DELETE removes vectors from ChromaDB, deletes DB record, and deletes file."""
        app.dependency_overrides[get_current_user] = lambda: self.owner
        app.dependency_overrides[get_db] = lambda: self.fake_db

        mock_vector_index = MagicMock()
        with patch("app.api.document._get_vector_index", return_value=mock_vector_index):
            with patch("app.api.document.accessible_doc_ids", return_value=[self.doc_id]):
                with patch("app.services.semantic_cache.invalidate_document_cache") as mock_cache:
                    resp = self.client.delete(f"/api/documents/{self.doc_id}")

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["message"], "Document deleted successfully.")
        # Vector index delete must be invoked
        mock_vector_index.delete_document.assert_called_once_with(self.doc_id)
        # DB row deleted and committed
        self.assertTrue(self.fake_db.deleted)
        self.assertTrue(self.fake_db.committed)
        # File on disk unlinked
        self.assertFalse(self.file_path.exists())
        # Semantic cache invalidated
        mock_cache.assert_called_once_with(self.doc_id)

    def test_repeated_deletion_returns_404(self):
        """Repeated DELETE on an already deleted document returns 404."""
        app.dependency_overrides[get_current_user] = lambda: self.owner
        app.dependency_overrides[get_db] = lambda: self.fake_db

        mock_vector_index = MagicMock()
        with patch("app.api.document._get_vector_index", return_value=mock_vector_index):
            with patch("app.api.document.accessible_doc_ids", return_value=[self.doc_id]):
                # First delete
                resp1 = self.client.delete(f"/api/documents/{self.doc_id}")
                self.assertEqual(resp1.status_code, 200)

                # Repeated delete
                resp2 = self.client.delete(f"/api/documents/{self.doc_id}")
                self.assertEqual(resp2.status_code, 404)

    def test_chroma_unavailable_aborts_deletion_and_preserves_db_and_file(self):
        """If ChromaDB fails, deletion must return 503 and preserve PostgreSQL and file storage."""
        app.dependency_overrides[get_current_user] = lambda: self.owner
        app.dependency_overrides[get_db] = lambda: self.fake_db

        mock_vector_index = MagicMock()
        mock_vector_index.delete_document.side_effect = RuntimeError("ChromaDB connection refused: 503")

        with patch("app.api.document._get_vector_index", return_value=mock_vector_index):
            with patch("app.api.document.accessible_doc_ids", return_value=[self.doc_id]):
                resp = self.client.delete(f"/api/documents/{self.doc_id}")

        self.assertEqual(resp.status_code, 503)
        self.assertIn("Vector index is unavailable", resp.json()["detail"])
        # Document in DB MUST NOT be deleted
        self.assertFalse(self.fake_db.deleted)
        # File on disk MUST remain intact
        self.assertTrue(self.file_path.exists())

    def test_reconcile_orphaned_vectors(self):
        """Reconciliation scans ChromaDB and purges vectors for documents not in DB."""
        mock_index = MagicMock()
        mock_col = MagicMock()
        mock_index._get_collection.return_value = mock_col

        doc_live = uuid.uuid4()
        doc_orphan = uuid.uuid4()

        mock_col.get.return_value = {
            "metadatas": [
                {"doc_id": str(doc_live)},
                {"doc_id": str(doc_orphan)},
            ]
        }

        mock_db = MagicMock()
        mock_db.scalars.return_value.all.return_value = [doc_live]

        purged = reconcile_orphaned_vectors(mock_db, vector_index=mock_index)
        self.assertEqual(purged, 1)
        mock_index.delete_document.assert_called_once_with(doc_orphan)


if __name__ == "__main__":
    unittest.main()
