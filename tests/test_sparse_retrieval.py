import os
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import Mock

from sqlalchemy.schema import CreateIndex
from sqlalchemy.dialects import postgresql

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models import Chunk, Document
from app.services.retrieval import search_chunks_sparse


class SparseRetrievalTests(unittest.TestCase):
    def test_search_uses_ranked_postgres_fts_and_permission_join(self):
        allowed_document_id = uuid.uuid4()
        chunk = Chunk(
            id=uuid.uuid4(),
            doc_id=allowed_document_id,
            doc_version=3,
            owner_id=uuid.uuid4(),
            page_start=7,
            page_end=8,
            section_path="Annual Report/Revenue",
            content_type="paragraph",
            text="Revenue increased during the year.",
            embed_text="unused for sparse search",
            token_count=6,
            element_ids=[uuid.uuid4()],
        )
        db = Mock()
        db.execute.return_value.all.return_value = [(chunk, 0.75)]

        results = search_chunks_sparse(
            db,
            "revenue increased",
            allowed_document_ids=[allowed_document_id],
            limit=4,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, chunk.id)
        self.assertEqual(results[0].score, 0.75)
        self.assertEqual(results[0].doc_id, allowed_document_id)
        self.assertEqual(results[0].doc_version, 3)
        self.assertEqual(results[0].owner_id, chunk.owner_id)
        self.assertEqual((results[0].page_start, results[0].page_end), (7, 8))
        self.assertEqual(results[0].text, chunk.text)

        statement = db.execute.call_args.args[0]
        sql = str(statement.compile(dialect=postgresql.dialect()))
        self.assertIn("websearch_to_tsquery('english'", sql)
        self.assertIn("ts_rank_cd(to_tsvector('english'", sql)
        self.assertIn("JOIN documents", sql)
        self.assertIn("documents.status !=", sql)
        self.assertIn("document_chunks.doc_id IN", sql)
        self.assertIn("ORDER BY score DESC", sql)

    def test_empty_permission_scope_fails_closed_without_database_query(self):
        db = Mock()

        results = search_chunks_sparse(
            db,
            "private keyword",
            allowed_document_ids=[],
        )

        self.assertEqual(results, [])
        db.execute.assert_not_called()

    def test_blank_query_and_invalid_limit_are_rejected(self):
        db = Mock()

        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            search_chunks_sparse(db, "  ", allowed_document_ids=[uuid.uuid4()])
        with self.assertRaisesRegex(ValueError, "must be positive"):
            search_chunks_sparse(
                db,
                "revenue",
                allowed_document_ids=[uuid.uuid4()],
                limit=0,
            )
        db.execute.assert_not_called()

    def test_chunk_model_registers_expression_gin_index_on_original_text(self):
        indexes = {index.name: index for index in Chunk.__table__.indexes}
        fts_index = indexes["ix_document_chunks_text_fts"]
        compiled = str(CreateIndex(fts_index).compile(dialect=postgresql.dialect()))

        self.assertEqual(fts_index.dialect_options["postgresql"]["using"], "gin")
        self.assertIn("to_tsvector('english', text)", compiled)
        self.assertIn("USING gin", compiled)


@unittest.skipUnless(
    os.getenv("TEST_DATABASE_URL"),
    "Set TEST_DATABASE_URL to run PostgreSQL FTS integration tests.",
)
class PostgreSQLSparseRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session

        from app.database.base import Base

        cls.engine = create_engine(os.environ["TEST_DATABASE_URL"])
        Base.metadata.create_all(cls.engine)
        for index in Chunk.__table__.indexes:
            if index.name == "ix_document_chunks_text_fts":
                index.create(cls.engine, checkfirst=True)
        cls.session_factory = Session

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        self.db = self.session_factory(self.engine)
        self.created_document_ids = []

    def tearDown(self):
        if self.created_document_ids:
            self.db.query(Document).filter(
                Document.id.in_(self.created_document_ids)
            ).delete(synchronize_session=False)
            self.db.commit()
        self.db.close()

    def _add_document(self, *, status="uploaded", filename="fts-test.txt"):
        document = Document(
            filename=filename,
            stored_filename=f"{uuid.uuid4()}.txt",
            file_type="txt",
            file_size=1,
            file_path="/tmp/fts-test.txt",
            status=status,
        )
        self.db.add(document)
        self.db.flush()
        self.created_document_ids.append(document.id)
        return document

    def _add_chunk(self, document, text):
        chunk = Chunk(
            doc_id=document.id,
            doc_version=1,
            page_start=1,
            page_end=1,
            section_path="test",
            content_type="paragraph",
            text=text,
            embed_text=text,
            token_count=len(text.split()),
            element_ids=[],
            strategy="test",
        )
        self.db.add(chunk)
        self.db.flush()
        return chunk

    def test_keyword_ranking_permissions_and_deleted_document_exclusion(self):
        allowed = self._add_document(filename="allowed.txt")
        unauthorized = self._add_document(filename="unauthorized.txt")
        deleted = self._add_document(status="deleted", filename="deleted.txt")

        strongest = self._add_chunk(
            allowed,
            "revenue growth revenue growth revenue growth",
        )
        weaker = self._add_chunk(allowed, "revenue grew modestly")
        unauthorized_chunk = self._add_chunk(
            unauthorized,
            "revenue growth revenue growth",
        )
        deleted_chunk = self._add_chunk(
            deleted,
            "revenue growth revenue growth",
        )
        self.db.commit()

        results = search_chunks_sparse(
            self.db,
            "revenue growth",
            allowed_document_ids=[allowed.id, deleted.id],
        )

        self.assertEqual([result.chunk_id for result in results], [strongest.id, weaker.id])
        self.assertGreater(results[0].score, results[1].score)
        self.assertNotIn(unauthorized_chunk.id, [result.chunk_id for result in results])
        self.assertNotIn(deleted_chunk.id, [result.chunk_id for result in results])
