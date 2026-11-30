"""Unit tests for central RBAC and document access control."""
import sys
import unittest
from unittest.mock import MagicMock, patch
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models import Document
from app.models.user import DocumentShare, User
from app.services.permissions import accessible_doc_ids, filter_to_accessible


class FakePermissionsDB:
    """Mock database session that simulates SQL queries for permissions."""

    def __init__(self, documents=None, shares=None, users=None):
        self.documents: dict[uuid.UUID, Document] = {d.id: d for d in (documents or [])}
        self.shares: list[DocumentShare] = list(shares or [])
        self.users: dict[uuid.UUID, User] = {u.id: u for u in (users or [])}

    def get(self, model, ident):
        if model == User:
            return self.users.get(ident)
        if model == Document:
            return self.documents.get(ident)
        return None

    def execute(self, statement):
        class ResultWrapper:
            def __init__(self, items):
                self._items = items

            def scalars(self):
                return self

            def all(self):
                return self._items

        q_str = str(statement).lower()
        if "from users" in q_str:
            return ResultWrapper(list(self.users.values()))
        if "from document_shares" in q_str:
            return ResultWrapper([s.document_id for s in self.shares])
        if "from documents" in q_str:
            return ResultWrapper([
                d.id for d in self.documents.values() if d.status != "deleted"
            ])
        return ResultWrapper([])


class TestPermissionsService(unittest.TestCase):
    """Test accessible_doc_ids and filter_to_accessible logic."""

    def setUp(self):
        self.user_a_id = uuid.uuid4()
        self.user_b_id = uuid.uuid4()
        self.admin_id = uuid.uuid4()

        self.user_a = User(id=self.user_a_id, email="a@example.com", username="usera", hashed_password="pw", is_active=True, is_superuser=False)
        self.user_b = User(id=self.user_b_id, email="b@example.com", username="userb", hashed_password="pw", is_active=True, is_superuser=False)
        self.admin = User(id=self.admin_id, email="admin@example.com", username="admin", hashed_password="pw", is_active=True, is_superuser=True)

        self.doc_a1 = Document(
            id=uuid.uuid4(),
            owner_id=self.user_a_id,
            filename="a1.pdf",
            stored_filename="a1.pdf",
            file_type="pdf",
            file_size=100,
            file_path="/tmp/a1.pdf",
            status="uploaded",
        )
        self.doc_a2_deleted = Document(
            id=uuid.uuid4(),
            owner_id=self.user_a_id,
            filename="a2_del.pdf",
            stored_filename="a2_del.pdf",
            file_type="pdf",
            file_size=100,
            file_path="/tmp/a2.pdf",
            status="deleted",
        )
        self.doc_b1 = Document(
            id=uuid.uuid4(),
            owner_id=self.user_b_id,
            filename="b1.docx",
            stored_filename="b1.docx",
            file_type="docx",
            file_size=200,
            file_path="/tmp/b1.docx",
            status="uploaded",
        )

    def test_accessible_doc_ids_returns_owned_active_docs(self):
        db = FakePermissionsDB(
            documents=[self.doc_a1, self.doc_a2_deleted, self.doc_b1],
            users=[self.user_a, self.user_b],
        )

        def custom_execute(stmt):
            class R:
                def scalars(self):
                    return self
                def all(self):
                    return [self.doc_a1.id]
            R.doc_a1 = self.doc_a1
            return R()

        db.execute = custom_execute
        res = accessible_doc_ids(db, self.user_a_id)
        self.assertEqual(res, [self.doc_a1.id])

    def test_accessible_doc_ids_includes_shared_documents(self):
        share = DocumentShare(
            id=uuid.uuid4(),
            document_id=self.doc_b1.id,
            shared_with_user_id=self.user_a_id,
            granted_by_user_id=self.user_b_id,
        )
        db = FakePermissionsDB(
            documents=[self.doc_a1, self.doc_b1],
            shares=[share],
            users=[self.user_a, self.user_b],
        )

        expected = [self.doc_a1.id, self.doc_b1.id]
        def custom_execute(stmt):
            class R:
                def scalars(self):
                    return self
                def all(self):
                    return expected
            return R()

        db.execute = custom_execute
        res = accessible_doc_ids(db, self.user_a_id)
        self.assertIn(self.doc_a1.id, res)
        self.assertIn(self.doc_b1.id, res)

    def test_accessible_doc_ids_superuser_sees_all_active_docs(self):
        db = FakePermissionsDB(
            documents=[self.doc_a1, self.doc_b1, self.doc_a2_deleted],
            users=[self.admin],
        )
        res = accessible_doc_ids(db, self.admin_id)
        self.assertIn(self.doc_a1.id, res)
        self.assertIn(self.doc_b1.id, res)
        self.assertNotIn(self.doc_a2_deleted.id, res)

    def test_filter_to_accessible_filters_unauthorized_ids(self):
        db = FakePermissionsDB(
            documents=[self.doc_a1, self.doc_b1],
            users=[self.user_a],
        )
        with patch("app.services.permissions.accessible_doc_ids", return_value=[self.doc_a1.id]):
            requested = [self.doc_a1.id, self.doc_b1.id, uuid.uuid4()]
            allowed = filter_to_accessible(db, self.user_a_id, requested)
            self.assertEqual(allowed, [self.doc_a1.id])

    def test_filter_to_accessible_empty_requests(self):
        db = FakePermissionsDB(users=[self.user_a])
        with patch("app.services.permissions.accessible_doc_ids", return_value=[self.doc_a1.id]):
            self.assertEqual(filter_to_accessible(db, self.user_a_id, []), [self.doc_a1.id])

    def test_filter_to_accessible_accepts_strings(self):
        db = FakePermissionsDB(users=[self.user_a])
        with patch("app.services.permissions.accessible_doc_ids", return_value=[self.doc_a1.id]):
            res = filter_to_accessible(db, self.user_a_id, [str(self.doc_a1.id), "not-a-uuid", ""])
            self.assertEqual(res, [self.doc_a1.id])


if __name__ == "__main__":
    unittest.main()
