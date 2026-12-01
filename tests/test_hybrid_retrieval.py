import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models import Chunk, Document
from app.services.embeddings import EmbeddingVector
from app.services.reranking import RerankResponse, RerankResult
from app.services.retrieval import (
    HybridRetrievalResponse,
    HybridRetriever,
    HybridSearchResult,
    SparseSearchResult,
    search_hybrid,
)
from app.services.vector_index import DenseSearchResult


def make_chunk_model(
    *,
    chunk_id=None,
    doc_id=None,
    text="Authoritative text from PostgreSQL database.",
    doc_version=1,
    page_start=2,
    page_end=3,
    section_path="Section A/Overview",
    content_type="paragraph",
    token_count=12,
    strategy="structure_aware",
    element_ids=None,
    owner_id=None,
):
    return Chunk(
        id=chunk_id or uuid.uuid4(),
        doc_id=doc_id or uuid.uuid4(),
        doc_version=doc_version,
        owner_id=owner_id,
        page_start=page_start,
        page_end=page_end,
        section_path=section_path,
        content_type=content_type,
        text=text,
        embed_text="unused for fetch",
        token_count=token_count,
        element_ids=element_ids or [uuid.uuid4()],
        strategy=strategy,
    )


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.doc_id = uuid.uuid4()
        self.chunk_1 = make_chunk_model(
            doc_id=self.doc_id,
            text="Authoritative chunk 1 content.",
            page_start=1,
            page_end=2,
        )
        self.chunk_2 = make_chunk_model(
            doc_id=self.doc_id,
            text="Authoritative chunk 2 content.",
            page_start=5,
            page_end=6,
        )

        # Mock embedder
        self.embedder = Mock()
        self.embedder.embed_query.return_value = EmbeddingVector(
            vector=[0.6, 0.8],
            model_name="BAAI/bge-base-en-v1.5",
            model_version="v1.5",
            dimension=2,
        )

        # Mock vector index
        self.vector_index = Mock()
        self.vector_index.query_similarity.return_value = [
            DenseSearchResult(
                chunk_id=self.chunk_1.id,
                score=0.92,
                doc_id=self.doc_id,
                doc_version=1,
                content_type="paragraph",
                page_start=1,
            ),
            DenseSearchResult(
                chunk_id=self.chunk_2.id,
                score=0.75,
                doc_id=self.doc_id,
                doc_version=1,
                content_type="paragraph",
                page_start=5,
            ),
        ]

        # Mock reranker
        self.reranker = Mock()

        def mock_rerank(query, candidates, top_n=5, **kwargs):
            results = []
            for idx, c in enumerate(candidates[:top_n]):
                results.append(
                    RerankResult(
                        chunk_id=c.chunk_id,
                        rerank_score=0.98 - idx * 0.16,
                        doc_id=c.doc_id,
                        doc_version=c.doc_version,
                        content_type=c.content_type,
                        page_start=c.page_start,
                        rrf_score=c.score if hasattr(c, "score") else None,
                        rrf_rank=idx + 1,
                    )
                )
            return RerankResponse(
                results=results,
                latency_ms=12.5,
                model_name="BAAI/bge-reranker-base",
                candidates_count=len(candidates),
            )

        self.reranker.rerank.side_effect = mock_rerank

        self.retriever = HybridRetriever(
            embedder=self.embedder,
            vector_index=self.vector_index,
            reranker=self.reranker,
            dense_limit=30,
            sparse_limit=30,
            fusion_top_k=20,
            final_top_k=5,
        )

    def test_full_pipeline_execution_and_order(self):
        query = "annual earnings report"
        db = Mock()

        # Mock sparse retrieval
        sparse_item = SparseSearchResult(
            chunk_id=self.chunk_1.id,
            score=0.45,
            doc_id=self.doc_id,
            doc_version=1,
            owner_id=None,
            page_start=1,
            page_end=2,
            section_path="Section A/Overview",
            content_type="paragraph",
            text="Temporary sparse text",
            element_ids=[],
        )

        # Mock db execute for authoritative chunk fetch
        db.execute.return_value.all.return_value = [
            (self.chunk_1, "report.pdf", "uploaded"),
            (self.chunk_2, "report.pdf", "uploaded"),
        ]

        with patch(
            "app.services.retrieval.hybrid.search_chunks_sparse",
            return_value=[sparse_item],
        ) as mock_sparse:
            response = self.retriever.retrieve(
                db,
                query,
                allowed_document_ids=[self.doc_id],
                top_k=2,
            )

        self.assertIsInstance(response, HybridRetrievalResponse)
        self.assertEqual(len(response), 2)

        # 1. Verify query embedding was called
        self.embedder.embed_query.assert_called_once_with(query)

        # 2. Verify dense search was called with query vector and top 30
        self.vector_index.query_similarity.assert_called_once_with(
            query_vector=[0.6, 0.8],
            top_k=30,
            allowed_document_ids=[self.doc_id],
        )

        # 3. Verify sparse search was called with top 30
        mock_sparse.assert_called_once_with(
            db,
            query=query,
            allowed_document_ids=[self.doc_id],
            limit=30,
        )

        # 4. Verify reranker was called
        self.reranker.rerank.assert_called_once()

        # 5. Verify authoritative text from PostgreSQL is returned (NOT Chroma text)
        first = response[0]
        self.assertEqual(first.chunk_id, self.chunk_1.id)
        self.assertEqual(first.text, "Authoritative chunk 1 content.")
        self.assertEqual(first.document_filename, "report.pdf")
        self.assertEqual(first.score, 0.98)
        self.assertEqual(first.rerank_score, 0.98)

        # 6. Verify stage latencies are exposed
        latencies = response.latencies
        self.assertGreaterEqual(latencies.embed_ms, 0.0)
        self.assertGreaterEqual(latencies.dense_ms, 0.0)
        self.assertGreaterEqual(latencies.sparse_ms, 0.0)
        self.assertGreaterEqual(latencies.fusion_ms, 0.0)
        self.assertEqual(latencies.rerank_ms, 12.5)
        self.assertGreaterEqual(latencies.db_fetch_ms, 0.0)
        self.assertGreaterEqual(latencies.total_ms, 0.0)

    def test_fail_closed_on_empty_allowed_documents(self):
        db = Mock()

        # Empty list
        res_empty = self.retriever.retrieve(db, "query", allowed_document_ids=[])
        self.assertEqual(len(res_empty), 0)
        self.assertEqual(res_empty.total_candidates, 0)
        self.embedder.embed_query.assert_not_called()
        self.vector_index.query_similarity.assert_not_called()
        db.execute.assert_not_called()

        # None / whitespace ID
        res_none = self.retriever.retrieve(db, "query", allowed_document_ids=["  "])
        self.assertEqual(len(res_none), 0)
        self.embedder.embed_query.assert_not_called()

    def test_never_trusts_chromadb_for_chunk_text(self):
        query = "verification query"
        db = Mock()

        # DB has authoritative text
        db.execute.return_value.all.return_value = [
            (self.chunk_1, "annual.pdf", "uploaded"),
        ]

        with patch("app.services.retrieval.hybrid.search_chunks_sparse", return_value=[]):
            response = self.retriever.retrieve(
                db,
                query,
                allowed_document_ids=[self.doc_id],
                top_k=1,
            )

        self.assertEqual(len(response), 1)
        # Even if Chroma has no text, the final result text is guaranteed from PostgreSQL
        self.assertEqual(response[0].text, self.chunk_1.text)
        self.assertEqual(response[0].token_count, self.chunk_1.token_count)
        self.assertEqual(response[0].strategy, self.chunk_1.strategy)
        self.assertEqual(response[0].document_filename, "annual.pdf")

    def test_min_rerank_score_filters_low_score_chunks(self):
        query = "irrelevant query"
        db = Mock()
        db.execute.return_value.all.return_value = [
            (self.chunk_1, "annual.pdf", "uploaded"),
        ]
        self.reranker.rerank.side_effect = None
        self.reranker.rerank.return_value = RerankResponse(
            results=[
                RerankResult(
                    chunk_id=self.chunk_1.id,
                    rerank_score=0.003,
                    doc_id=self.doc_id,
                    doc_version=1,
                    content_type="paragraph",
                    text="Low score chunk",
                    rrf_score=0.016,
                    rrf_rank=1,
                )
            ],
            model_name="mock-reranker",
            candidates_count=1,
            latency_ms=5.0,
        )
        with patch("app.services.retrieval.hybrid.search_chunks_sparse", return_value=[]):
            response = self.retriever.retrieve(
                db,
                query,
                allowed_document_ids=[self.doc_id],
                top_k=5,
                min_rerank_score=0.05,
            )
        self.assertEqual(len(response), 0)

    def test_final_permission_check_excludes_unauthorized_and_deleted_docs(self):
        query = "security query"
        db = Mock()

        unauthorized_doc_id = uuid.uuid4()
        unauthorized_chunk = make_chunk_model(
            doc_id=unauthorized_doc_id,
            text="Confidential data.",
        )
        deleted_chunk = make_chunk_model(
            doc_id=self.doc_id,
            text="Deleted document data.",
        )

        # Mock vector index returning unauthorized and deleted chunk IDs
        self.vector_index.query_similarity.return_value = [
            DenseSearchResult(
                chunk_id=unauthorized_chunk.id,
                score=0.99,
                doc_id=unauthorized_doc_id,
                doc_version=1,
                content_type="paragraph",
            ),
            DenseSearchResult(
                chunk_id=deleted_chunk.id,
                score=0.95,
                doc_id=self.doc_id,
                doc_version=1,
                content_type="paragraph",
            ),
            DenseSearchResult(
                chunk_id=self.chunk_1.id,
                score=0.80,
                doc_id=self.doc_id,
                doc_version=1,
                content_type="paragraph",
            ),
        ]

        # Reranker passes them through
        self.reranker.rerank.side_effect = lambda query, candidates, top_n, **kwargs: RerankResponse(
            results=[
                RerankResult(
                    chunk_id=c.chunk_id,
                    rerank_score=0.9 - idx * 0.1,
                    doc_id=c.doc_id,
                    doc_version=1,
                    content_type="paragraph",
                )
                for idx, c in enumerate(candidates)
            ],
            latency_ms=5.0,
            model_name="test-reranker",
            candidates_count=len(candidates),
        )

        # In PostgreSQL:
        # - unauthorized_chunk is excluded by SQL WHERE doc_id IN allowed_doc_ids
        # - deleted_chunk has status="deleted", so it is excluded
        # - chunk_1 is authorized and uploaded
        db.execute.return_value.all.return_value = [
            (self.chunk_1, "valid.pdf", "uploaded"),
            # Suppose DB returned deleted doc or unauthorized if somehow fetched:
            (deleted_chunk, "deleted.pdf", "deleted"),
            (unauthorized_chunk, "secret.pdf", "uploaded"),
        ]

        with patch("app.services.retrieval.hybrid.search_chunks_sparse", return_value=[]):
            response = self.retriever.retrieve(
                db,
                query,
                allowed_document_ids=[self.doc_id],  # only self.doc_id is allowed!
            )

        # Only chunk_1 should survive the final permission-scope check
        self.assertEqual(len(response), 1)
        self.assertEqual(response[0].chunk_id, self.chunk_1.id)
        self.assertEqual(response[0].doc_id, self.doc_id)

    def test_graceful_degradation_on_service_failure(self):
        query = "resilience query"
        db = Mock()

        # 1. Dense retrieval fails with exception
        self.vector_index.query_similarity.side_effect = RuntimeError("Chroma server down")

        sparse_item = SparseSearchResult(
            chunk_id=self.chunk_1.id,
            score=0.50,
            doc_id=self.doc_id,
            doc_version=1,
            owner_id=None,
            page_start=1,
            page_end=2,
            section_path="root",
            content_type="paragraph",
            text="Sparse content",
            element_ids=[],
        )

        db.execute.return_value.all.return_value = [
            (self.chunk_1, "file.pdf", "uploaded"),
        ]

        with patch(
            "app.services.retrieval.hybrid.search_chunks_sparse",
            return_value=[sparse_item],
        ):
            # Should NOT raise RuntimeError; gracefully falls back to sparse results
            response = self.retriever.retrieve(
                db,
                query,
                allowed_document_ids=[self.doc_id],
            )

        self.assertEqual(len(response), 1)
        self.assertEqual(response[0].chunk_id, self.chunk_1.id)

        # 2. Both dense and sparse fail
        self.vector_index.query_similarity.side_effect = RuntimeError("Chroma down")
        with patch(
            "app.services.retrieval.hybrid.search_chunks_sparse",
            side_effect=RuntimeError("PostgreSQL FTS error"),
        ):
            res_both_fail = self.retriever.retrieve(
                db,
                query,
                allowed_document_ids=[self.doc_id],
            )
        self.assertEqual(len(res_both_fail), 0)

    def test_convenience_function_search_hybrid(self):
        query = "function test"
        db = Mock()
        db.execute.return_value.all.return_value = [
            (self.chunk_1, "test.pdf", "uploaded"),
        ]

        with patch("app.services.retrieval.hybrid.search_chunks_sparse", return_value=[]):
            response = search_hybrid(
                db,
                query,
                allowed_document_ids=[self.doc_id],
                retriever=self.retriever,
                top_k=1,
            )

        self.assertEqual(len(response), 1)
        self.assertEqual(response[0].chunk_id, self.chunk_1.id)

    def test_multi_query_retrieval_fuses_original_and_rewritten_with_rrf(self):
        query = "give its example"
        rewritten = "give example of complicated RPC"
        db = Mock()
        db.execute.return_value.all.return_value = [
            (self.chunk_1, "test.pdf", "processed"),
            (self.chunk_2, "test.pdf", "processed"),
        ]
        db.scalars.return_value.all.return_value = []

        sparse_q1 = [
            SparseSearchResult(
                chunk_id=self.chunk_2.id,
                score=0.95,
                doc_id=self.doc_id,
                doc_version=1,
                owner_id=None,
                page_start=5,
                page_end=6,
                section_path="Section A",
                content_type="paragraph",
                text=self.chunk_2.text,
                element_ids=[],
            )
        ]

        with patch("app.services.retrieval.hybrid.search_chunks_sparse", side_effect=[[], sparse_q1]) as mock_sparse:
            response = self.retriever.retrieve(
                db,
                query,
                extra_queries=[rewritten],
                allowed_document_ids=[self.doc_id],
                top_k=5,
            )

        self.assertEqual(self.embedder.embed_query.call_count, 2)
        self.assertEqual(mock_sparse.call_count, 2)
        self.assertGreaterEqual(len(response), 2)
        # Reranker received standalone rewritten query and section-prefixed text
        rerank_call = self.reranker.rerank.call_args
        self.assertEqual(rerank_call.args[0], rewritten)
        self.assertTrue(any("[Section A/Overview]" in c.text for c in rerank_call.args[1]))


if __name__ == "__main__":
    unittest.main()
