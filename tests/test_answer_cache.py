"""Unit tests for exact-match answer cache."""
import unittest
import uuid

from app.services.answer_cache.cache import AnswerCache, CachedAnswer
from app.services.answer_cache.normalizer import normalize_query


class TestAnswerCache(unittest.TestCase):
    def setUp(self):
        self.cache = AnswerCache(redis_client=None)
        self.cache.reset_metrics()
        self.user_a_id = uuid.uuid4()
        self.user_b_id = uuid.uuid4()
        self.doc_1_id = uuid.uuid4()
        self.doc_2_id = uuid.uuid4()

    def tearDown(self):
        # Isolate tests and clean up only this test's own data from Redis / in-memory cache
        if hasattr(self, "cache"):
            self.cache.invalidate_user(self.user_a_id)
            self.cache.invalidate_user(self.user_b_id)
            self.cache.invalidate_document(self.doc_1_id)
            self.cache.invalidate_document(self.doc_2_id)
            self.cache.reset_metrics()

    def test_query_normalizer(self):
        q1 = "  What was the total revenue in Q3 2026?!!  "
        self.assertEqual(normalize_query(q1), "what was the total revenue in q3 2026")

        q2 = "What   is   the   CEO  salary?\n"
        self.assertEqual(normalize_query(q2), "what is the ceo salary")

    def test_exact_match_cache_hit(self):
        # Set cache entry
        self.cache.set(
            query="What was total revenue in Q3?",
            user_id=self.user_a_id,
            answer="Revenue was $42.8M.",
            citations=[{"document_filename": "report.pdf", "doc_id": str(self.doc_1_id)}],
            referenced_doc_ids=[self.doc_1_id],
        )

        # Exact query match
        hit = self.cache.get(
            query="  what was total revenue in q3?  ",
            user_id=self.user_a_id,
            allowed_doc_ids=[self.doc_1_id],
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit.cache_type, "exact")
        self.assertEqual(hit.answer, "Revenue was $42.8M.")
        self.assertEqual(hit.similarity, 1.0)
        self.assertEqual(len(hit.citations), 1)

    def test_paraphrase_misses_exact_only_cache(self):
        self.cache.set(
            query="what was total revenue in q3?",
            user_id=self.user_a_id,
            answer="Revenue was $42.8M.",
            citations=[{"document_filename": "report.pdf", "doc_id": str(self.doc_1_id)}],
            referenced_doc_ids=[self.doc_1_id],
        )

        # Paraphrased query must miss (no similarity-based cache lookup)
        hit = self.cache.get(
            query="tell me q3 total revenue",
            user_id=self.user_a_id,
            allowed_doc_ids=[self.doc_1_id],
        )
        self.assertIsNone(hit)

    def test_near_miss_rejected(self):
        self.cache.set(
            query="what was total revenue in q3?",
            user_id=self.user_a_id,
            answer="Revenue was $42.8M in Q3.",
            citations=[],
            referenced_doc_ids=[self.doc_1_id],
        )

        # Near-miss query about Q4 instead of Q3
        hit = self.cache.get(
            query="what was total revenue in q4?",
            user_id=self.user_a_id,
            allowed_doc_ids=[self.doc_1_id],
        )
        # Must be rejected (cache miss)
        self.assertIsNone(hit)

    def test_cross_user_isolation(self):
        self.cache.set(
            query="What is the CEO salary?",
            user_id=self.user_a_id,
            answer="Confidential: $1M.",
            citations=[],
            referenced_doc_ids=[self.doc_1_id],
        )

        # User B asks identical question
        hit_user_b = self.cache.get(
            query="What is the CEO salary?",
            user_id=self.user_b_id,
            allowed_doc_ids=[self.doc_1_id],
        )
        # Must be None (no cross-user cache leakage)
        self.assertIsNone(hit_user_b)

    def test_permission_aware_cache_access(self):
        self.cache.set(
            query="What was total revenue in Q3?",
            user_id=self.user_a_id,
            answer="Revenue was $42.8M.",
            citations=[],
            referenced_doc_ids=[self.doc_1_id, self.doc_2_id],
        )

        # If user only has access to doc_1 but not doc_2:
        hit = self.cache.get(
            query="What was total revenue in Q3?",
            user_id=self.user_a_id,
            allowed_doc_ids=[self.doc_1_id],  # missing doc_2
        )
        # Must be rejected because doc_2 is not accessible
        self.assertIsNone(hit)

    def test_reverse_document_invalidation(self):
        self.cache.set(
            query="What was total revenue in Q3?",
            user_id=self.user_a_id,
            answer="Revenue was $42.8M.",
            citations=[],
            referenced_doc_ids=[self.doc_1_id],
        )

        # Document is updated or deleted -> invalidate
        invalidated_count = self.cache.invalidate_document(self.doc_1_id)
        self.assertGreaterEqual(invalidated_count, 1)

        # Subsequent query must miss
        hit = self.cache.get(
            query="What was total revenue in Q3?",
            user_id=self.user_a_id,
            allowed_doc_ids=[self.doc_1_id],
        )
        self.assertIsNone(hit)

    def test_cache_metrics(self):
        self.cache.reset_metrics()
        self.cache.set(
            query="What is the CEO salary?",
            user_id=self.user_a_id,
            answer="$1M",
            citations=[],
            referenced_doc_ids=[self.doc_1_id],
        )
        # Hit
        self.cache.get("What is the CEO salary?", user_id=self.user_a_id, allowed_doc_ids=[self.doc_1_id])
        # Miss
        self.cache.get("Unknown question?", user_id=self.user_a_id, allowed_doc_ids=[self.doc_1_id])

        metrics = self.cache.get_metrics()
        self.assertEqual(metrics["hits"], 1)
        self.assertEqual(metrics["misses"], 1)
        self.assertEqual(metrics["hit_ratio"], 0.5)
        self.assertGreater(metrics["estimated_latency_savings_ms"], 0.0)

        # Verify user-isolated total entries count
        user_metrics = self.cache.get_metrics(user_id=self.user_a_id)
        self.assertEqual(user_metrics["total_cached_entries"], 1)

    def test_chunk_strategy_invalidation(self):
        cache_v1 = AnswerCache(
            redis_client=None,
            chunk_strategy="structure_aware",
        )
        cache_v1.set(
            query="What is the CEO salary?",
            user_id=self.user_a_id,
            answer="Old v1 answer",
            citations=[],
            referenced_doc_ids=[self.doc_1_id],
        )
        # Same strategy hits
        self.assertIsNotNone(
            cache_v1.get("What is the CEO salary?", user_id=self.user_a_id, allowed_doc_ids=[self.doc_1_id])
        )
        # Re-chunked strategy misses
        cache_v2 = AnswerCache(
            redis_client=None,
            chunk_strategy="hierarchical_v2",
        )
        self.assertIsNone(
            cache_v2.get("What is the CEO salary?", user_id=self.user_a_id, allowed_doc_ids=[self.doc_1_id])
        )

    def test_per_user_lru_eviction_cap(self):
        lru_cache = AnswerCache(
            redis_client=None,
            max_entries_per_user=2,
        )
        lru_cache.set("what was total revenue in q3?", self.user_a_id, "Ans1", [], [self.doc_1_id])
        lru_cache.set("what is the ceo salary?", self.user_a_id, "Ans2", [], [self.doc_1_id])
        # Touch first entry so second becomes LRU
        self.assertIsNotNone(
            lru_cache.get("what was total revenue in q3?", self.user_a_id, [self.doc_1_id])
        )
        # Insert 3rd entry -> should evict "what is the ceo salary?" (LRU)
        lru_cache.set("unknown question?", self.user_a_id, "Ans3", [], [self.doc_1_id])
        metrics = lru_cache.get_metrics(user_id=self.user_a_id)
        self.assertEqual(metrics["total_cached_entries"], 2)
        self.assertIsNone(
            lru_cache.get("what is the ceo salary?", self.user_a_id, [self.doc_1_id])
        )


if __name__ == "__main__":
    unittest.main()
