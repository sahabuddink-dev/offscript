"""Unit tests for Semantic Cache (Module 5)."""
import unittest
import uuid
from unittest.mock import MagicMock, patch

from app.models.document import Document
from app.services.embeddings.bge import EmbeddingVector
from app.services.semantic_cache.cache import CachedAnswer, SemanticCache
from app.services.semantic_cache.normalizer import (
    extract_entities_and_numbers,
    normalize_query,
    queries_have_entity_number_mismatch,
)


class FakeEmbedder:
    """Mock embedder returning deterministic normalized vectors."""

    def __init__(self):
        # Maps query text to synthetic 4D vector
        self.vectors = {
            "what was total revenue in q3?": [1.0, 0.0, 0.0, 0.0],
            "tell me q3 total revenue": [0.99, 0.14, 0.0, 0.0],  # Dot product ~ 0.99
            "what was total revenue in q4?": [0.70, 0.71, 0.0, 0.0],
            "what is the ceo salary?": [0.0, 1.0, 0.0, 0.0],
            "how much does the ceo make?": [0.0, 0.98, 0.19, 0.0],  # Dot product ~ 0.98
            "what is the cto salary?": [0.0, 0.85, 0.52, 0.0],
            "unknown question?": [0.0, 0.0, 0.0, 1.0],
        }

    def embed_passages(self, texts):
        results = []
        for text in texts:
            clean = text.lower().strip()
            # If known, return vector, else generate hash-based vector
            if clean in self.vectors:
                vec = self.vectors[clean]
            else:
                # Deterministic normalized 4D vector
                h = hash(clean) % 1000
                vec = [float(h % 10), float((h // 10) % 10), 1.0, 1.0]
                norm = sum(x * x for x in vec) ** 0.5
                vec = [x / norm for x in vec]
            results.append(
                EmbeddingVector(
                    vector=vec,
                    model_name="fake-bge",
                    model_version="v1.5",
                    dimension=len(vec),
                )
            )
        return results

    def embed_query(self, query):
        return self.embed_passages([query])[0]


class TestSemanticCache(unittest.TestCase):
    def setUp(self):
        self.embedder = FakeEmbedder()
        self.cache = SemanticCache(redis_client=None, embedder=self.embedder, similarity_threshold=0.90)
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

    def test_entity_and_number_mismatch_guard(self):
        # Year mismatch
        self.assertTrue(
            queries_have_entity_number_mismatch(
                "What was the revenue in 2024?",
                "What was the revenue in 2025?",
            )
        )

        # Quarter mismatch
        self.assertTrue(
            queries_have_entity_number_mismatch(
                "What was the revenue in Q1?",
                "What was the revenue in Q2?",
            )
        )

        # Number mismatch
        self.assertTrue(
            queries_have_entity_number_mismatch(
                "Explain the 15% partner discount",
                "Explain the 25% partner discount",
            )
        )

        # Paraphrase without conflict
        self.assertFalse(
            queries_have_entity_number_mismatch(
                "What was the total revenue in Q3 2026?",
                "Can you tell me the Q3 2026 total revenue?",
            )
        )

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

    def test_semantic_match_cache_hit(self):
        self.cache.set(
            query="what was total revenue in q3?",
            user_id=self.user_a_id,
            answer="Revenue was $42.8M.",
            citations=[{"document_filename": "report.pdf", "doc_id": str(self.doc_1_id)}],
            referenced_doc_ids=[self.doc_1_id],
        )

        # Semantic paraphrase
        hit = self.cache.get(
            query="tell me q3 total revenue",
            user_id=self.user_a_id,
            allowed_doc_ids=[self.doc_1_id],
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit.cache_type, "semantic")
        self.assertGreaterEqual(hit.similarity, 0.90)
        self.assertEqual(hit.answer, "Revenue was $42.8M.")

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
        cache_v1 = SemanticCache(
            redis_client=None,
            embedder=self.embedder,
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
        cache_v2 = SemanticCache(
            redis_client=None,
            embedder=self.embedder,
            chunk_strategy="hierarchical_v2",
        )
        self.assertIsNone(
            cache_v2.get("What is the CEO salary?", user_id=self.user_a_id, allowed_doc_ids=[self.doc_1_id])
        )

    def test_per_user_lru_eviction_cap(self):
        lru_cache = SemanticCache(
            redis_client=None,
            embedder=self.embedder,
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
