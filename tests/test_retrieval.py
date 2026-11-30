"""Unit and API tests for the retrieval endpoint (POST /api/retrieval/query)."""
import sys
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
from app.models.user import User
from app.services.retrieval.hybrid import (
    HybridRetrievalResponse,
    HybridSearchResult,
    HybridStageLatencies,
)


class TestRetrievalAPI(unittest.TestCase):
    def setUp(self):
        self.user_id = uuid.uuid4()
        self.user = User(
            id=self.user_id,
            email="researcher@example.com",
            username="researcher",
            hashed_password="pw",
            is_active=True,
            is_superuser=False,
        )
        self.doc_id_1 = uuid.uuid4()
        self.doc_id_2 = uuid.uuid4()

        self.fake_db = MagicMock()

        def _override_get_db():
            yield self.fake_db

        def _override_get_current_user():
            return self.user

        app.dependency_overrides[get_db] = _override_get_db
        app.dependency_overrides[get_current_user] = _override_get_current_user
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_query_success_with_accessible_docs(self):
        chunk_id = uuid.uuid4()
        mock_result = HybridSearchResult(
            chunk_id=chunk_id,
            doc_id=self.doc_id_1,
            doc_version=1,
            content_type="paragraph",
            text="Authoritative chunk text from PostgreSQL.",
            score=0.95,
            page_start=1,
            page_end=1,
            section_path="Intro",
            rerank_score=0.95,
            rrf_score=0.032,
            rrf_rank=1,
            dense_rank=1,
            sparse_rank=2,
            document_filename="report.pdf",
            metadata={"source": "report.pdf"},
        )
        fake_response = HybridRetrievalResponse(
            results=[mock_result],
            query="quarterly revenue",
            total_candidates=10,
            latencies=HybridStageLatencies(
                embed_ms=5.0,
                dense_ms=10.0,
                sparse_ms=8.0,
                fusion_ms=1.0,
                rerank_ms=15.0,
                db_fetch_ms=2.0,
                total_ms=41.0,
            ),
        )

        with patch("app.api.retrieval.accessible_doc_ids", return_value=[self.doc_id_1]), \
             patch("app.api.retrieval._get_retriever") as mock_get_retriever:
            mock_retriever = MagicMock()
            mock_retriever.retrieve.return_value = fake_response
            mock_get_retriever.return_value = mock_retriever

            res = self.client.post(
                "/api/retrieval/query",
                json={"query": "quarterly revenue", "top_k": 5},
            )
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertEqual(data["query"], "quarterly revenue")
            self.assertEqual(data["total_candidates"], 10)
            self.assertEqual(len(data["results"]), 1)
            item = data["results"][0]
            self.assertEqual(item["chunk_id"], str(chunk_id))
            self.assertEqual(item["doc_id"], str(self.doc_id_1))
            self.assertEqual(item["text"], "Authoritative chunk text from PostgreSQL.")
            self.assertEqual(item["score"], 0.95)
            self.assertEqual(item["rrf_rank"], 1)
            self.assertIn("latencies", data)
            self.assertEqual(data["latencies"]["total_ms"], 41.0)

    def test_query_with_explicit_doc_filter_intersects_accessible(self):
        with patch("app.api.retrieval.filter_to_accessible", return_value=[self.doc_id_1]) as mock_filter, \
             patch("app.api.retrieval._get_retriever") as mock_get_retriever:
            mock_retriever = MagicMock()
            mock_retriever.retrieve.return_value = HybridRetrievalResponse(
                results=[], query="test", total_candidates=0, latencies=HybridStageLatencies()
            )
            mock_get_retriever.return_value = mock_retriever

            res = self.client.post(
                "/api/retrieval/query",
                json={"query": "test", "document_ids": [str(self.doc_id_1), str(self.doc_id_2)]},
            )
            self.assertEqual(res.status_code, 200)
            mock_filter.assert_called_once()
            # Allowed passed to retriever should only be the accessible doc_id_1
            mock_retriever.retrieve.assert_called_once_with(
                self.fake_db, "test", allowed_document_ids=[self.doc_id_1], top_k=5
            )

    def test_query_fails_closed_when_no_accessible_documents(self):
        # User has zero accessible docs
        with patch("app.api.retrieval.accessible_doc_ids", return_value=[]), \
             patch("app.api.retrieval._get_retriever") as mock_get_retriever:
            res = self.client.post(
                "/api/retrieval/query",
                json={"query": "secret data"},
            )
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertEqual(data["results"], [])
            self.assertEqual(data["total_candidates"], 0)
            # The retriever should never have been invoked
            mock_get_retriever.assert_not_called()

    def test_query_empty_or_whitespace_raises_422(self):
        res1 = self.client.post("/api/retrieval/query", json={"query": ""})
        self.assertEqual(res1.status_code, 422)

        res2 = self.client.post("/api/retrieval/query", json={"query": "   "})
        self.assertEqual(res2.status_code, 422)

    def test_query_unauthenticated_returns_401(self):
        app.dependency_overrides.pop(get_current_user, None)
        res = self.client.post("/api/retrieval/query", json={"query": "test query"})
        self.assertEqual(res.status_code, 401)


if __name__ == "__main__":
    unittest.main()
