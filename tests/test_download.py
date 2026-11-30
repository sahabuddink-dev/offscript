"""Unit and API tests for the document download endpoint (GET /api/documents/{id}/download)."""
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


class FakeDownloadDB:
    def __init__(self, document=None):
        self.doc = document

    def get(self, model, ident):
        if model == Document and self.doc and self.doc.id == ident:
            return self.doc
        return None


class TestDocumentDownloadAPI(unittest.TestCase):
    def setUp(self):
        self.owner = User(
            id=uuid.uuid4(),
            email="owner@example.com",
            username="owner",
            hashed_password="pw",
            is_active=True,
            is_superuser=False,
        )
        self.other_user = User(
            id=uuid.uuid4(),
            email="other@example.com",
            username="other",
            hashed_password="pw",
            is_active=True,
            is_superuser=False,
        )

        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self.temp_dir.name)
        # Patch STORAGE_DIR in app.api.document to our temp storage
        self.storage_patcher = patch("app.api.document.STORAGE_DIR", self.storage_dir)
        self.storage_patcher.start()

        self.doc_id = uuid.uuid4()
        self.stored_name = f"{self.doc_id}.pdf"
        self.stored_file = self.storage_dir / self.stored_name
        self.file_content = b"%PDF-1.4 Fake PDF stream bytes content"
        self.stored_file.write_bytes(self.file_content)

        self.doc = Document(
            id=self.doc_id,
            owner_id=self.owner.id,
            filename="quarterly_report.pdf",
            stored_filename=self.stored_name,
            file_type="pdf",
            file_size=len(self.file_content),
            file_path=str(self.stored_file),
            status="uploaded",
        )
        self.fake_db = FakeDownloadDB(self.doc)

        def _override_get_db():
            yield self.fake_db

        def _override_get_current_user():
            return self.owner

        app.dependency_overrides[get_db] = _override_get_db
        app.dependency_overrides[get_current_user] = _override_get_current_user
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        self.storage_patcher.stop()
        self.temp_dir.cleanup()

    def test_download_success_owner(self):
        with patch("app.api.document.accessible_doc_ids", return_value=[self.doc_id]):
            res = self.client.get(f"/api/documents/{self.doc_id}/download")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.content, self.file_content)
            self.assertIn("application/pdf", res.headers.get("content-type", ""))
            content_disp = res.headers.get("content-disposition", "")
            self.assertIn("attachment", content_disp)
            self.assertIn("quarterly_report.pdf", content_disp)
            # Internal path must never appear in response headers
            for header_val in res.headers.values():
                self.assertNotIn(str(self.stored_file), header_val)

    def test_download_success_with_share(self):
        # User is other_user, but doc is in accessible_doc_ids (via share)
        app.dependency_overrides[get_current_user] = lambda: self.other_user
        with patch("app.api.document.accessible_doc_ids", return_value=[self.doc_id]):
            res = self.client.get(f"/api/documents/{self.doc_id}/download")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.content, self.file_content)

    def test_download_unauthorized_user_returns_404(self):
        # Other user has no permission -> returns 404 to avoid enumeration
        app.dependency_overrides[get_current_user] = lambda: self.other_user
        with patch("app.api.document.accessible_doc_ids", return_value=[]):
            res = self.client.get(f"/api/documents/{self.doc_id}/download")
            self.assertEqual(res.status_code, 404)
            self.assertIn("not found", res.json()["detail"].lower())

    def test_download_deleted_document_returns_404(self):
        self.doc.status = "deleted"
        with patch("app.api.document.accessible_doc_ids", return_value=[self.doc_id]):
            res = self.client.get(f"/api/documents/{self.doc_id}/download")
            self.assertEqual(res.status_code, 404)

    def test_download_missing_physical_file_returns_404(self):
        self.stored_file.unlink()
        with patch("app.api.document.accessible_doc_ids", return_value=[self.doc_id]):
            res = self.client.get(f"/api/documents/{self.doc_id}/download")
            self.assertEqual(res.status_code, 404)
            self.assertIn("not available", res.json()["detail"].lower())

    def test_download_unauthenticated_returns_401(self):
        # Remove current_user override to trigger real auth check
        app.dependency_overrides.pop(get_current_user, None)
        res = self.client.get(f"/api/documents/{self.doc_id}/download")
        self.assertEqual(res.status_code, 401)


if __name__ == "__main__":
    unittest.main()
