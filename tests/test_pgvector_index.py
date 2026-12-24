"""Unit and integration tests for PgVectorIndex."""
from __future__ import annotations

import os
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models.chunk import Chunk
from app.services.embeddings import BGEEmbedder
from app.services.vector_index import DenseSearchResult, PgVectorIndex


class FakeEncoder:
    def encode(self, sentences, **_kwargs):
        vectors = []
        for text in sentences:
            lower = text.lower()
            if "alpha" in lower:
                vectors.append([1.0] + [0.0] * 767)
            elif "beta" in lower:
                vectors.append([0.0, 1.0] + [0.0] * 766)
            else:
                vectors.append([0.0, 0.0, 1.0] + [0.0] * 765)
        return vectors


class PgVectorIndexUnitTests(unittest.TestCase):
    def setUp(self):
        self.embedder = BGEEmbedder(encoder=FakeEncoder())
        self.index = PgVectorIndex(embedder=self.embedder, batch_size=2)

    def test_validates_inputs(self):
        with self.assertRaises(ValueError):
            PgVectorIndex(embedder=self.embedder, batch_size=0)
        with self.assertRaises(ValueError):
            self.index.query_similarity([], allowed_document_ids=[uuid.uuid4()])
        with self.assertRaises(ValueError):
            self.index.query_similarity([1.0, 0.0], top_k=0, allowed_document_ids=[uuid.uuid4()])
        with self.assertRaises(ValueError):
            self.index.delete_document_version(uuid.uuid4(), 0)

    def test_query_similarity_empty_permissions_fails_closed(self):
        mock_db = MagicMock()
        self.assertEqual(self.index.query_similarity([1.0, 0.0], top_k=5, allowed_document_ids=[], db=mock_db), [])
        self.assertEqual(self.index.query_similarity([1.0, 0.0], top_k=5, allowed_document_ids=None, db=mock_db), [])
        mock_db.execute.assert_not_called()

    def test_upsert_and_reindex_sets_embedding_and_clears_stale(self):
        doc_id = uuid.uuid4()
        c1 = Chunk(
            id=uuid.uuid4(),
            doc_id=doc_id,
            doc_version=1,
            content_type="paragraph",
            text="alpha text",
            embed_text="alpha text",
            is_parent=False,
        )
        parent = Chunk(
            id=uuid.uuid4(),
            doc_id=doc_id,
            doc_version=1,
            content_type="section",
            text="parent text",
            embed_text="parent text",
            is_parent=True,
        )
        mock_db = MagicMock()
        count = self.index.reindex_document_version([c1, parent], doc_id=doc_id, doc_version=1, db=mock_db)

        self.assertEqual(count, 1)
        self.assertEqual(len(c1.embedding), 768)
        self.assertEqual(c1.embedding_model, self.embedder.model_name)
        self.assertEqual(c1.embedding_model_version, self.embedder.model_version)
        self.assertIsNone(parent.embedding)
        mock_db.execute.assert_called_once()

    def test_reindex_rejects_mismatched_doc_or_version(self):
        doc_id = uuid.uuid4()
        other = Chunk(
            id=uuid.uuid4(),
            doc_id=uuid.uuid4(),
            doc_version=1,
            content_type="paragraph",
            text="text",
            embed_text="text",
        )
        with self.assertRaises(ValueError):
            self.index.reindex_document_version([other], doc_id=doc_id, doc_version=1, db=MagicMock())


@unittest.skipUnless(
    os.getenv("TEST_DATABASE_URL"),
    "Set TEST_DATABASE_URL to run pgvector PostgreSQL integration tests.",
)
class PgVectorIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sqlalchemy import create_engine, text
        from sqlalchemy.orm import Session
        from app.database.base import Base

        cls.engine = create_engine(os.environ["TEST_DATABASE_URL"])
        with cls.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(cls.engine)
        cls.session_factory = Session

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def test_pgvector_cosine_search_scoping_and_deletion(self):
        from app.models.document import Document

        embedder = BGEEmbedder(encoder=FakeEncoder())
        index = PgVectorIndex(embedder=embedder)

        doc1_id = uuid.uuid4()
        doc2_id = uuid.uuid4()
        with self.session_factory(self.engine) as db:
            db.add_all([
                Document(
                    id=doc1_id,
                    filename="doc1.txt",
                    stored_filename=f"{doc1_id}.txt",
                    file_type="txt",
                    file_size=10,
                    file_path="/tmp/doc1.txt",
                    status="uploaded",
                ),
                Document(
                    id=doc2_id,
                    filename="doc2.txt",
                    stored_filename=f"{doc2_id}.txt",
                    file_type="txt",
                    file_size=10,
                    file_path="/tmp/doc2.txt",
                    status="uploaded",
                ),
            ])
            db.flush()
            c1 = Chunk(
                id=uuid.uuid4(),
                doc_id=doc1_id,
                doc_version=1,
                content_type="paragraph",
                text="alpha doc1",
                embed_text="alpha doc1",
                is_parent=False,
            )
            c2 = Chunk(
                id=uuid.uuid4(),
                doc_id=doc2_id,
                doc_version=1,
                content_type="paragraph",
                text="beta doc2",
                embed_text="beta doc2",
                is_parent=False,
            )
            db.add_all([c1, c2])
            db.flush()

            index.reindex_document_version([c1], doc_id=doc1_id, doc_version=1, db=db)
            index.reindex_document_version([c2], doc_id=doc2_id, doc_version=1, db=db)
            db.commit()

            q_alpha = [1.0] + [0.0] * 767
            res_all = index.query_similarity(q_alpha, top_k=5, allowed_document_ids=[doc1_id, doc2_id], db=db)
            self.assertEqual(len(res_all), 2)
            self.assertIsInstance(res_all[0], DenseSearchResult)
            self.assertEqual(res_all[0].chunk_id, c1.id)
            self.assertAlmostEqual(res_all[0].score, 1.0, places=4)

            res_scoped = index.query_similarity(q_alpha, top_k=5, allowed_document_ids=[doc2_id], db=db)
            self.assertEqual([r.chunk_id for r in res_scoped], [c2.id])

            # Delete doc1 via PostgreSQL cascade
            db.delete(db.get(Document, doc1_id))
            db.commit()

            res_after_delete = index.query_similarity(q_alpha, top_k=5, allowed_document_ids=[doc1_id, doc2_id], db=db)
            self.assertEqual([r.chunk_id for r in res_after_delete], [c2.id])

            # Cleanup doc2
            db.delete(db.get(Document, doc2_id))
            db.commit()


if __name__ == "__main__":
    unittest.main()
