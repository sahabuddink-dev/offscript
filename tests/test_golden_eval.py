"""Unit tests for Phase 0 golden evaluation dataset and percentile helpers."""
import unittest

from app.services.evaluation.golden_eval import (
    DEFAULT_GOLDEN_PATH,
    load_golden_questions,
    percentile,
)


class GoldenEvalTests(unittest.TestCase):
    def test_golden_dataset_structure_and_coverage(self):
        questions = load_golden_questions(DEFAULT_GOLDEN_PATH)
        self.assertGreaterEqual(len(questions), 40)

        categories = {q.category for q in questions}
        for expected_cat in ("direct", "multi_section", "table_lookup", "number_lookup", "unanswerable"):
            self.assertIn(expected_cat, categories)

        answerable = [q for q in questions if q.is_answerable]
        unanswerable = [q for q in questions if not q.is_answerable]
        self.assertGreaterEqual(len(answerable), 30)
        self.assertGreaterEqual(len(unanswerable), 5)

        for q in answerable:
            self.assertTrue(q.expected_doc)
            self.assertTrue(q.expected_doc_id)
            if (q.expected_doc or "").lower().endswith((".pdf", ".pptx")):
                self.assertTrue(len(q.expected_pages) >= 1, f"Missing expected_pages for {q.id}")
            self.assertTrue(q.reference_answer.strip())

    def test_percentile_calculation(self):
        self.assertEqual(percentile([], 50), 0.0)
        self.assertEqual(percentile([10.0], 95), 10.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50), 30.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95), 48.0)


if __name__ == "__main__":
    unittest.main()
