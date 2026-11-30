import sys
import unittest
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.retrieval import (
    FusedSearchResult,
    SparseSearchResult,
    fuse_rrf,
    reciprocal_rank_fusion,
)
from app.services.vector_index import DenseSearchResult


def make_dense_result(
    *,
    chunk_id=None,
    doc_id=None,
    score=0.95,
    distance=0.05,
    doc_version=1,
    page_start=3,
    content_type="paragraph",
    owner_id=None,
    metadata=None,
):
    return DenseSearchResult(
        chunk_id=chunk_id or uuid.uuid4(),
        score=score,
        doc_id=doc_id or uuid.uuid4(),
        doc_version=doc_version,
        content_type=content_type,
        page_start=page_start,
        owner_id=owner_id,
        distance=distance,
        metadata=metadata or {},
    )


def make_sparse_result(
    *,
    chunk_id=None,
    doc_id=None,
    score=0.45,
    doc_version=1,
    page_start=3,
    page_end=4,
    section_path="root/intro",
    content_type="paragraph",
    text="Sample extracted chunk text for sparse search.",
    element_ids=None,
    owner_id=None,
):
    return SparseSearchResult(
        chunk_id=chunk_id or uuid.uuid4(),
        score=score,
        doc_id=doc_id or uuid.uuid4(),
        doc_version=doc_version,
        owner_id=owner_id,
        page_start=page_start,
        page_end=page_end,
        section_path=section_path,
        content_type=content_type,
        text=text,
        element_ids=element_ids or [uuid.uuid4()],
    )


class RRFFusionTests(unittest.TestCase):
    def test_ranking_and_score_accumulation(self):
        doc_id = uuid.uuid4()
        chunk_a = uuid.uuid4()
        chunk_b = uuid.uuid4()
        chunk_c = uuid.uuid4()
        chunk_d = uuid.uuid4()

        # Dense ranking: [A (rank 1), B (rank 2), C (rank 3)]
        dense_results = [
            make_dense_result(chunk_id=chunk_a, doc_id=doc_id, score=0.99),
            make_dense_result(chunk_id=chunk_b, doc_id=doc_id, score=0.85),
            make_dense_result(chunk_id=chunk_c, doc_id=doc_id, score=0.70),
        ]

        # Sparse ranking: [B (rank 1), D (rank 2)]
        sparse_results = [
            make_sparse_result(chunk_id=chunk_b, doc_id=doc_id, score=0.50),
            make_sparse_result(chunk_id=chunk_d, doc_id=doc_id, score=0.30),
        ]

        k = 60
        results = reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            k=k,
            top_k=10,
        )

        # Expected scores:
        # B: 1/(60+2) [dense rank 2] + 1/(60+1) [sparse rank 1] = 1/62 + 1/61
        expected_score_b = (1.0 / 62) + (1.0 / 61)
        # A: 1/(60+1) [dense rank 1] = 1/61
        expected_score_a = 1.0 / 61
        # D: 1/(60+2) [sparse rank 2] = 1/62
        expected_score_d = 1.0 / 62
        # C: 1/(60+3) [dense rank 3] = 1/63
        expected_score_c = 1.0 / 63

        self.assertEqual(len(results), 4)

        # B should be boosted to rank 1 because it appeared in both dense and sparse
        self.assertEqual(results[0].chunk_id, chunk_b)
        self.assertAlmostEqual(results[0].score, expected_score_b, places=7)

        # A is second
        self.assertEqual(results[1].chunk_id, chunk_a)
        self.assertAlmostEqual(results[1].score, expected_score_a, places=7)

        # D is third
        self.assertEqual(results[2].chunk_id, chunk_d)
        self.assertAlmostEqual(results[2].score, expected_score_d, places=7)

        # C is fourth
        self.assertEqual(results[3].chunk_id, chunk_c)
        self.assertAlmostEqual(results[3].score, expected_score_c, places=7)

        # Verify strict descending order
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_ranking_ignores_raw_scores(self):
        # Even if raw score in dense is very high (0.999), rank 2 gives 1/(k+2)
        # An item at rank 1 with lower raw score (0.1) gets 1/(k+1)
        chunk_1 = uuid.uuid4()
        chunk_2 = uuid.uuid4()

        dense_results = [
            make_dense_result(chunk_id=chunk_1, score=0.10),  # rank 1
            make_dense_result(chunk_id=chunk_2, score=0.999),  # rank 2
        ]

        results = reciprocal_rank_fusion(dense_results, [], k=60)
        self.assertEqual(results[0].chunk_id, chunk_1)
        self.assertEqual(results[1].chunk_id, chunk_2)
        self.assertAlmostEqual(results[0].score, 1.0 / 61, places=7)
        self.assertAlmostEqual(results[1].score, 1.0 / 62, places=7)

    def test_deduplication_and_intra_list_duplicates(self):
        chunk_a = uuid.uuid4()

        # List containing duplicate chunk_a
        dense_results = [
            make_dense_result(chunk_id=chunk_a),  # rank 1
            make_dense_result(chunk_id=chunk_a),  # duplicate inside same list
        ]
        sparse_results = [
            make_sparse_result(chunk_id=chunk_a),  # rank 1
        ]

        results = reciprocal_rank_fusion(dense_results, sparse_results, k=60)
        self.assertEqual(len(results), 1)
        # Score should only accumulate once from dense (rank 1) and once from sparse (rank 1)
        expected_score = (1.0 / 61) + (1.0 / 61)
        self.assertAlmostEqual(results[0].score, expected_score, places=7)

    def test_metadata_preservation(self):
        doc_id = uuid.uuid4()
        owner_id = uuid.uuid4()
        chunk_id = uuid.uuid4()
        element_id = uuid.uuid4()

        dense_item = make_dense_result(
            chunk_id=chunk_id,
            doc_id=doc_id,
            score=0.88,
            distance=0.12,
            page_start=5,
            content_type="table",
            metadata={"source_system": "dense_vector", "custom_key": "val1"},
        )
        sparse_item = make_sparse_result(
            chunk_id=chunk_id,
            doc_id=doc_id,
            score=0.42,
            page_start=5,
            page_end=6,
            section_path="Chapter 2/Metrics",
            content_type="table",
            text="Exact table content retained from PostgreSQL FTS.",
            element_ids=[element_id],
            owner_id=owner_id,
        )

        results = reciprocal_rank_fusion([dense_item], [sparse_item], k=60)
        self.assertEqual(len(results), 1)
        res = results[0]

        self.assertIsInstance(res, FusedSearchResult)
        self.assertEqual(res.chunk_id, chunk_id)
        self.assertEqual(res.doc_id, doc_id)
        self.assertEqual(res.doc_version, 1)
        self.assertEqual(res.content_type, "table")
        self.assertEqual(res.page_start, 5)
        self.assertEqual(res.page, 5)
        self.assertEqual(res.page_end, 6)
        self.assertEqual(res.section_path, "Chapter 2/Metrics")
        self.assertEqual(res.text, "Exact table content retained from PostgreSQL FTS.")
        self.assertEqual(res.element_ids, [element_id])
        self.assertEqual(res.owner_id, owner_id)

        # Check rank provenance
        self.assertEqual(res.dense_rank, 1)
        self.assertEqual(res.sparse_rank, 1)
        self.assertEqual(res.ranks, {"dense": 1, "sparse": 1})
        self.assertEqual(res.dense_score, 0.88)
        self.assertEqual(res.sparse_score, 0.42)

        # Check metadata merging
        self.assertEqual(res.metadata.get("source_system"), "dense_vector")
        self.assertEqual(res.metadata.get("custom_key"), "val1")

        # Check dict-like access
        self.assertEqual(res["chunk_id"], chunk_id)
        self.assertEqual(res["page"], 5)
        self.assertEqual(res.get("text"), "Exact table content retained from PostgreSQL FTS.")
        self.assertEqual(res.get("nonexistent", "fallback"), "fallback")

    def test_empty_inputs_handling(self):
        # Both empty
        self.assertEqual(reciprocal_rank_fusion([], []), [])
        self.assertEqual(reciprocal_rank_fusion(None, None), [])

        # Dense only
        chunk = uuid.uuid4()
        dense_only = reciprocal_rank_fusion([make_dense_result(chunk_id=chunk)], [])
        self.assertEqual(len(dense_only), 1)
        self.assertEqual(dense_only[0].chunk_id, chunk)
        self.assertAlmostEqual(dense_only[0].score, 1.0 / 61, places=7)
        self.assertEqual(dense_only[0].dense_rank, 1)
        self.assertIsNone(dense_only[0].sparse_rank)

        # Sparse only
        sparse_only = reciprocal_rank_fusion([], [make_sparse_result(chunk_id=chunk)])
        self.assertEqual(len(sparse_only), 1)
        self.assertEqual(sparse_only[0].chunk_id, chunk)
        self.assertAlmostEqual(sparse_only[0].score, 1.0 / 61, places=7)
        self.assertEqual(sparse_only[0].sparse_rank, 1)
        self.assertIsNone(sparse_only[0].dense_rank)

    def test_top_k_limiting(self):
        dense_results = [make_dense_result() for _ in range(15)]
        sparse_results = [make_sparse_result() for _ in range(15)]

        # Default top_k is 20
        results_default = reciprocal_rank_fusion(dense_results, sparse_results)
        self.assertEqual(len(results_default), 20)

        # Custom top_k = 5
        results_5 = reciprocal_rank_fusion(dense_results, sparse_results, top_k=5)
        self.assertEqual(len(results_5), 5)

        # Invalid top_k
        with self.assertRaisesRegex(ValueError, "top_k must be positive"):
            reciprocal_rank_fusion(dense_results, sparse_results, top_k=0)

    def test_k_parameter_validation_and_effect(self):
        dense_results = [make_dense_result()]
        sparse_results = [make_sparse_result()]

        # k = 10 -> score for rank 1 is 1/(10+1) = 1/11
        res_k10 = reciprocal_rank_fusion(dense_results, [], k=10)
        self.assertAlmostEqual(res_k10[0].score, 1.0 / 11, places=7)

        # Invalid k
        with self.assertRaisesRegex(ValueError, "k must be positive"):
            reciprocal_rank_fusion(dense_results, sparse_results, k=0)

    def test_alias_fuse_rrf(self):
        chunk = uuid.uuid4()
        res = fuse_rrf([make_dense_result(chunk_id=chunk)], [])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].chunk_id, chunk)


if __name__ == "__main__":
    unittest.main()
