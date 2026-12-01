"""Unit and API tests for Chat Sessions, Messages, and SSE Streaming."""
import json
import sys
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.deps import get_current_user
from app.database.connection import get_db
from app.main import app
from app.models.chat import ChatMessage, ChatSession
from app.models.user import User
from app.services.generation.gemini import GeminiGenerator
from app.services.retrieval.hybrid import (
    HybridRetrievalResponse,
    HybridSearchResult,
    HybridStageLatencies,
)


class FakeChatDB:
    """In-memory mock DB session for chat tests."""

    def __init__(self):
        self.sessions: dict[uuid.UUID, ChatSession] = {}
        self.messages: dict[uuid.UUID, ChatMessage] = {}
        self.filter_user_id: uuid.UUID | None = None

    def get(self, model, ident):
        if isinstance(ident, str):
            try:
                ident = uuid.UUID(ident)
            except ValueError:
                pass
        if model == ChatSession:
            return self.sessions.get(ident)
        if model == ChatMessage:
            return self.messages.get(ident)
        return None

    def add(self, obj):
        if isinstance(obj, ChatSession):
            self.sessions[obj.id] = obj
            if not hasattr(obj, "messages") or obj.messages is None:
                obj.messages = []
            if not hasattr(obj, "created_at") or obj.created_at is None:
                obj.created_at = datetime.now(timezone.utc)
            if not hasattr(obj, "updated_at") or obj.updated_at is None:
                obj.updated_at = datetime.now(timezone.utc)
        elif isinstance(obj, ChatMessage):
            self.messages[obj.id] = obj
            if not hasattr(obj, "created_at") or obj.created_at is None:
                obj.created_at = datetime.now(timezone.utc)
            session = self.sessions.get(obj.session_id)
            if session:
                if not hasattr(session, "messages") or session.messages is None:
                    session.messages = []
                session.messages.append(obj)

    def commit(self):
        pass

    def flush(self):
        pass

    def refresh(self, obj):
        pass

    def delete(self, obj):
        if isinstance(obj, ChatSession):
            self.sessions.pop(obj.id, None)
            self.messages = {k: m for k, m in self.messages.items() if m.session_id != obj.id}

    def execute(self, stmt):
        class Row:
            def __init__(self, s, count):
                self._s = s
                self._c = count

            def __iter__(self):
                return iter((self._s, self._c))

        class ResultWrapper:
            def __init__(self, items):
                self._items = items

            def all(self):
                return self._items

        rows = []
        user_id_target = getattr(self, "filter_user_id", None)
        for s in sorted(self.sessions.values(), key=lambda x: x.updated_at, reverse=True):
            if user_id_target and s.user_id != user_id_target:
                continue
            count = sum(1 for m in self.messages.values() if m.session_id == s.id)
            rows.append(Row(s, count))
        return ResultWrapper(rows)


class TestChatAPI(unittest.TestCase):
    def setUp(self):
        self.user_a_id = uuid.uuid4()
        self.user_a = User(
            id=self.user_a_id,
            email="user_a@example.com",
            username="user_a",
            hashed_password="pw",
            is_active=True,
            is_superuser=False,
        )

        self.user_b_id = uuid.uuid4()
        self.user_b = User(
            id=self.user_b_id,
            email="user_b@example.com",
            username="user_b",
            hashed_password="pw",
            is_active=True,
            is_superuser=False,
        )

        self.db = FakeChatDB()
        self.current_user = self.user_a
        self.db.filter_user_id = self.user_a_id

        def _override_get_db():
            yield self.db

        def _override_get_current_user():
            return self.current_user

        app.dependency_overrides[get_db] = _override_get_db
        app.dependency_overrides[get_current_user] = _override_get_current_user
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_create_and_list_sessions(self):
        res = self.client.post("/api/chat/sessions", json={"title": "Q3 Analysis"})
        self.assertEqual(res.status_code, 201)
        data = res.json()
        self.assertEqual(data["title"], "Q3 Analysis")
        session_id = data["id"]

        # List sessions
        list_res = self.client.get("/api/chat/sessions")
        self.assertEqual(list_res.status_code, 200)
        items = list_res.json()["sessions"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["id"], session_id)
        self.assertEqual(items[0]["message_count"], 0)

    def test_session_user_isolation(self):
        # Create session as user A
        res_a = self.client.post("/api/chat/sessions", json={"title": "User A Secrets"})
        session_id = res_a.json()["id"]

        # Switch current user to User B
        self.current_user = self.user_b
        self.db.filter_user_id = self.user_b_id

        # User B cannot get User A's session
        get_res = self.client.get(f"/api/chat/sessions/{session_id}")
        self.assertEqual(get_res.status_code, 404)

        # User B cannot delete User A's session
        del_res = self.client.delete(f"/api/chat/sessions/{session_id}")
        self.assertEqual(del_res.status_code, 404)

        # User B sees empty session list
        list_res = self.client.get("/api/chat/sessions")
        self.assertEqual(len(list_res.json()["sessions"]), 0)

    def test_delete_session(self):
        res = self.client.post("/api/chat/sessions", json={"title": "Temporary Chat"})
        session_id = res.json()["id"]

        del_res = self.client.delete(f"/api/chat/sessions/{session_id}")
        self.assertEqual(del_res.status_code, 204)

        get_res = self.client.get(f"/api/chat/sessions/{session_id}")
        self.assertEqual(get_res.status_code, 404)

    def test_post_message_grounded_response(self):
        # Create session
        res = self.client.post("/api/chat/sessions", json={"title": "Financial Inquiries"})
        session_id = res.json()["id"]

        doc_id = uuid.uuid4()
        chunk_id = uuid.uuid4()
        mock_result = HybridSearchResult(
            chunk_id=chunk_id,
            doc_id=doc_id,
            doc_version=1,
            content_type="paragraph",
            text="ACME total revenue reached $42.8 million in Q3 2024.",
            score=0.95,
            page_start=1,
            page_end=1,
            section_path="Summary",
            rerank_score=0.95,
            rrf_score=0.032,
            rrf_rank=1,
            dense_rank=1,
            sparse_rank=1,
            document_filename="financials.pdf",
            metadata={},
        )
        fake_retrieval = HybridRetrievalResponse(
            results=[mock_result],
            query="revenue",
            total_candidates=1,
            latencies=HybridStageLatencies(
                embed_ms=1.0,
                dense_ms=2.0,
                sparse_ms=1.0,
                fusion_ms=0.5,
                rerank_ms=5.0,
                db_fetch_ms=1.0,
                total_ms=10.5,
            ),
        )

        from app.services.generation.gemini import GeminiGenerator
        with patch("app.api.chat.accessible_doc_ids", return_value=[doc_id]), \
             patch("app.api.chat._get_retriever") as mock_get_retriever, \
             patch("app.api.chat._get_generator", return_value=GeminiGenerator(api_key="")):
            mock_retriever = MagicMock()
            mock_retriever.retrieve.return_value = fake_retrieval
            mock_get_retriever.return_value = mock_retriever

            msg_res = self.client.post(
                f"/api/chat/sessions/{session_id}/messages",
                json={"content": "What was the total revenue in Q3?", "top_k": 3},
            )
            self.assertEqual(msg_res.status_code, 200)
            data = msg_res.json()
            self.assertEqual(data["role"], "assistant")
            self.assertIn("[S1]", data["content"])
            self.assertIn("42.8", data["content"])
            self.assertEqual(len(data["citations"]), 1)
            self.assertEqual(data["citations"][0]["citation_index"], 1)
            self.assertEqual(data["citations"][0]["document_filename"], "financials.pdf")
            self.assertIn("latencies", data)
            self.assertEqual(data["original_query"], "What was the total revenue in Q3?")
            self.assertIsNone(data["rewritten_query"])

    def test_stream_message_sse_events(self):
        res = self.client.post("/api/chat/sessions", json={"title": "Streaming Test"})
        session_id = res.json()["id"]

        doc_id = uuid.uuid4()
        chunk_id = uuid.uuid4()
        mock_result = HybridSearchResult(
            chunk_id=chunk_id,
            doc_id=doc_id,
            doc_version=1,
            content_type="paragraph",
            text="The enterprise platform is named OffScript.",
            score=0.98,
            page_start=1,
            page_end=1,
            section_path="Intro",
            rerank_score=0.98,
            rrf_score=0.032,
            rrf_rank=1,
            dense_rank=1,
            sparse_rank=1,
            document_filename="overview.pdf",
            metadata={},
        )
        fake_retrieval = HybridRetrievalResponse(
            results=[mock_result],
            query="name",
            total_candidates=1,
            latencies=HybridStageLatencies(
                embed_ms=1.0,
                dense_ms=1.0,
                sparse_ms=1.0,
                fusion_ms=0.5,
                rerank_ms=2.0,
                db_fetch_ms=1.0,
                total_ms=6.5,
            ),
        )

        from app.services.generation.gemini import GeminiGenerator
        with patch("app.api.chat.accessible_doc_ids", return_value=[doc_id]), \
             patch("app.api.chat._get_retriever") as mock_get_retriever, \
             patch("app.api.chat._get_generator", return_value=GeminiGenerator(api_key="")):
            mock_retriever = MagicMock()
            mock_retriever.retrieve.return_value = fake_retrieval
            mock_get_retriever.return_value = mock_retriever

            stream_res = self.client.post(
                f"/api/chat/sessions/{session_id}/messages/stream",
                json={"content": "What is the platform name?", "top_k": 3},
            )
            self.assertEqual(stream_res.status_code, 200)
            self.assertIn("text/event-stream", stream_res.headers["content-type"])

            body_text = stream_res.text
            self.assertIn("event: status", body_text)
            self.assertIn("event: delta", body_text)
            self.assertIn("event: citations", body_text)
            self.assertIn("event: done", body_text)


if __name__ == "__main__":
    unittest.main()
