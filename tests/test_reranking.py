import sys
import unittest
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.reranking import (
    BGEReranker,
    RerankResponse,
    RerankResult,
    rerank,
    rerank_candidates,
)
from app.services.retrieval import FusedSearchResult


class FakeCrossEncoder:
    def __init__(self, score_mapping=None):
        self.score_mapping = score_mapping or {}
        self.predict_calls = []

    def predict(self, pairs, **kwargs):
        self.predict_calls.append(list(pairs))
        scores = []
        for query, text in pairs:
            score = self.score_mapping.get((query, text), 0.5)
            scores.append(score)
        return scores


def make_fused_candidate(
    *,
    chunk_id=None,
    doc_id=None,
    score=0.032,
    doc_version=1,
    page_start=4,
    page_end=5,
    section_path="Section 1/Overview",
    content_type="paragraph",
    text="Quarterly revenue reached 120 million USD.",
    element_ids=None,
    owner_id=None,
    dense_rank=2,
    sparse_rank=1,
    dense_score=0.85,
    sparse_score=0.48,
    metadata=None,
):
    return FusedSearchResult(
        chunk_id=chunk_id or uuid.uuid4(),
        score=score,
        doc_id=doc_id or uuid.uuid4(),
        doc_version=doc_version,
        content_type=content_type,
        page_start=page_start,
        page_end=page_end,
        section_path=section_path,
        text=text,
        element_ids=element_ids or [uuid.uuid4()],
        owner_id=owner_id,
        dense_rank=dense_rank,
        sparse_rank=sparse_rank,
        ranks={"dense": dense_rank, "sparse": sparse_rank},
        dense_score=dense_score,
        sparse_score=sparse_score,
        metadata=metadata or {},
    )


class BGERerankerTests(unittest.TestCase):
    def test_lazy_loading(self):
        factory_calls = []

        def fake_factory(model_name, **kwargs):
            factory_calls.append(model_name)
            return FakeCrossEncoder()

        reranker = BGEReranker(
            model_name="BAAI/bge-reranker-base",
            encoder_factory=fake_factory,
        )

        # On initialization, encoder must not be loaded
        self.assertEqual(len(factory_calls), 0)
        self.assertIsNone(reranker._encoder)

        # Empty candidates should not trigger model loading
        res_empty = reranker.rerank("financial query", [])
        self.assertEqual(len(factory_calls), 0)
        self.assertEqual(len(res_empty), 0)

        # First call with candidates loads the encoder
        candidate = make_fused_candidate(text="Revenue report")
        reranker.rerank("financial query", [candidate])
        self.assertEqual(len(factory_calls), 1)
        self.assertEqual(factory_calls[0], "BAAI/bge-reranker-base")

        # Subsequent call reuses the loaded encoder
        reranker.rerank("financial query", [candidate])
        self.assertEqual(len(factory_calls), 1)

    def test_ranking(self):
        query = "quarterly earnings"
        cand_a = make_fused_candidate(text="Unrelated information about weather.")
        cand_b = make_fused_candidate(text="Quarterly earnings reached record high.")
        cand_c = make_fused_candidate(text="General financial discussion.")

        # Mapping: B is most relevant (0.95), C is medium (0.60), A is low (0.10)
        encoder = FakeCrossEncoder(
            score_mapping={
                (query, cand_a.text): 0.10,
                (query, cand_b.text): 0.95,
                (query, cand_c.text): 0.60,
            }
        )
        reranker = BGEReranker(encoder=encoder)

        # Input candidates in order [A, B, C]
        response = reranker.rerank(query, [cand_a, cand_b, cand_c], top_n=3)

        self.assertEqual(len(response), 3)
        # Should be reordered to B (0.95), C (0.60), A (0.10)
        self.assertEqual(response[0].chunk_id, cand_b.chunk_id)
        self.assertEqual(response[1].chunk_id, cand_c.chunk_id)
        self.assertEqual(response[2].chunk_id, cand_a.chunk_id)

        self.assertAlmostEqual(response[0].rerank_score, 0.95)
        self.assertAlmostEqual(response[1].rerank_score, 0.60)
        self.assertAlmostEqual(response[2].rerank_score, 0.10)

        # Check descending order
        scores = [r.rerank_score for r in response]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_metadata_preservation(self):
        query = "annual metrics"
        chunk_id = uuid.uuid4()
        doc_id = uuid.uuid4()
        owner_id = uuid.uuid4()
        element_id = uuid.uuid4()

        candidate = make_fused_candidate(
            chunk_id=chunk_id,
            doc_id=doc_id,
            score=0.0325,  # RRF score
            doc_version=2,
            page_start=10,
            page_end=11,
            section_path="Finance/Annual",
            content_type="table",
            text="Annual operating income was 50M.",
            element_ids=[element_id],
            owner_id=owner_id,
            dense_rank=1,
            sparse_rank=3,
            dense_score=0.91,
            sparse_score=0.44,
            metadata={"source": "annual_report.pdf"},
        )

        encoder = FakeCrossEncoder(score_mapping={(query, candidate.text): 0.88})
        reranker = BGEReranker(encoder=encoder)

        response = reranker.rerank(query, [candidate])
        self.assertEqual(len(response), 1)

        result = response[0]
        self.assertIsInstance(result, RerankResult)
        self.assertEqual(result.chunk_id, chunk_id)
        self.assertEqual(result.doc_id, doc_id)
        self.assertEqual(result.doc_version, 2)
        self.assertEqual(result.content_type, "table")
        self.assertEqual(result.page_start, 10)
        self.assertEqual(result.page_end, 11)
        self.assertEqual(result.page, 10)
        self.assertEqual(result.section_path, "Finance/Annual")
        self.assertEqual(result.text, "Annual operating income was 50M.")
        self.assertEqual(result.element_ids, [element_id])
        self.assertEqual(result.owner_id, owner_id)

        # Provenance checks
        self.assertAlmostEqual(result.rerank_score, 0.88)
        self.assertAlmostEqual(result.score, 0.88)
        self.assertAlmostEqual(result.rrf_score, 0.0325)
        self.assertEqual(result.rrf_rank, 1)
        self.assertEqual(result.dense_rank, 1)
        self.assertEqual(result.sparse_rank, 3)
        self.assertEqual(result.ranks, {"dense": 1, "sparse": 3})
        self.assertAlmostEqual(result.dense_score, 0.91)
        self.assertAlmostEqual(result.sparse_score, 0.44)
        self.assertEqual(result.metadata.get("source"), "annual_report.pdf")

        # Dict access checks
        self.assertEqual(result["chunk_id"], chunk_id)
        self.assertEqual(result["doc_id"], doc_id)
        self.assertEqual(result["page"], 10)
        self.assertEqual(result.get("section_path"), "Finance/Annual")
        self.assertEqual(result.get("nonexistent", "fallback"), "fallback")

    def test_empty_inputs_and_query_validation(self):
        encoder = FakeCrossEncoder()
        reranker = BGEReranker(encoder=encoder)

        # Empty candidates
        res_empty = reranker.rerank("some query", [])
        self.assertEqual(len(res_empty), 0)
        self.assertEqual(res_empty.latency_ms, 0.0)

        # None candidates
        res_none = reranker.rerank("some query", None)
        self.assertEqual(len(res_none), 0)
        self.assertEqual(res_none.latency_ms, 0.0)

        # Empty or whitespace query
        with self.assertRaisesRegex(ValueError, "Query cannot be empty"):
            reranker.rerank("", [make_fused_candidate()])
        with self.assertRaisesRegex(ValueError, "Query cannot be empty"):
            reranker.rerank("   ", [make_fused_candidate()])

    def test_top_k_and_max_candidates(self):
        query = "test query"
        candidates = [
            make_fused_candidate(text=f"Candidate text number {i}")
            for i in range(10)
        ]

        encoder = FakeCrossEncoder()
        reranker = BGEReranker(encoder=encoder)

        # top_n = 3 limits output to 3
        response_3 = reranker.rerank(query, candidates, top_n=3)
        self.assertEqual(len(response_3), 3)

        # top_k alias
        response_top_k = reranker.rerank(query, candidates, top_k=4)
        self.assertEqual(len(response_top_k), 4)

        # max_candidates limits how many are evaluated by cross-encoder
        encoder.predict_calls.clear()
        reranker.rerank(query, candidates, top_n=5, max_candidates=4)
        evaluated_pairs = encoder.predict_calls[0]
        self.assertEqual(len(evaluated_pairs), 4)

        # Invalid top_n
        with self.assertRaisesRegex(ValueError, "top_n must be positive"):
            reranker.rerank(query, candidates, top_n=0)

    def test_latency_measurement_and_exposure(self):
        query = "latency test"
        candidates = [make_fused_candidate(text="sample text")]
        encoder = FakeCrossEncoder()
        reranker = BGEReranker(encoder=encoder)

        response = reranker.rerank(query, candidates)
        self.assertGreaterEqual(response.latency_ms, 0.0)
        self.assertEqual(reranker.last_latency_ms, response.latency_ms)
        self.assertEqual(response[0].latency_ms, response.latency_ms)
        self.assertEqual(response.model_name, "BAAI/bge-reranker-base")
        self.assertEqual(response.candidates_count, 1)

        # Sequence interface checks
        self.assertEqual(len(response), 1)
        self.assertIn(response[0], list(response))

    def test_convenience_helpers(self):
        query = "convenience test"
        candidates = [make_fused_candidate(text="sample text")]
        encoder = FakeCrossEncoder()
        reranker = BGEReranker(encoder=encoder)

        res1 = rerank_candidates(query, candidates, reranker=reranker, top_n=1)
        self.assertEqual(len(res1), 1)

        res2 = rerank(query, candidates, reranker=reranker, top_n=1)
        self.assertEqual(len(res2), 1)


if __name__ == "__main__":
    unittest.main()
