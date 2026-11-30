"""Unit and benchmark tests for Cache Evaluation harness (Module 5)."""
import unittest

from app.services.semantic_cache.evaluator import (
    NEAR_MISS_PAIRS,
    PARAPHRASE_PAIRS,
    run_cache_evaluation,
)


class TestCacheEvaluationHarness(unittest.TestCase):
    def test_evaluator_pairs_coverage(self):
        self.assertEqual(len(PARAPHRASE_PAIRS), 30)
        self.assertEqual(len(NEAR_MISS_PAIRS), 30)
        self.assertEqual(len(PARAPHRASE_PAIRS) + len(NEAR_MISS_PAIRS), 60)

    def test_run_cache_evaluation_metrics(self):
        result = run_cache_evaluation()
        self.assertEqual(result.total_pairs, 60)
        self.assertEqual(result.paraphrase_pairs, 30)
        self.assertEqual(result.near_miss_pairs, 30)
        # Near-miss false hit rate must remain below 10%
        self.assertLessEqual(result.false_hit_rate, 0.10)
        # Latency reduction should be over 90%
        self.assertGreaterEqual(result.latency_reduction_pct, 90.0)


if __name__ == "__main__":
    unittest.main()
