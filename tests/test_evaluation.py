"""Unit tests for Evaluation Dataset and Metrics (Module 6)."""
import unittest

from app.services.evaluation.dataset import (
    BenchmarkDocument,
    BenchmarkQuestion,
    get_evaluation_corpus,
    get_evaluation_questions,
)
from app.services.evaluation.metrics import (
    compute_answer_correctness,
    compute_citation_metrics,
    compute_faithfulness,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_refusal_accuracy,
)


class TestEvaluationMetrics(unittest.TestCase):
    def test_recall_at_k(self):
        relevant = ["doc1", "doc2"]
        retrieved = ["doc3", "doc1", "doc2", "doc4"]
        # Perfect recall
        self.assertEqual(compute_recall_at_k(retrieved, relevant, k=3), 1.0)
        # Partial recall
        self.assertEqual(compute_recall_at_k(retrieved, relevant, k=2), 0.5)
        # Zero recall
        retrieved_none = ["doc5", "doc6"]
        self.assertEqual(compute_recall_at_k(retrieved_none, relevant, k=2), 0.0)
        # Empty relevant docs evaluates to 1.0
        self.assertEqual(compute_recall_at_k(retrieved, [], k=5), 1.0)

    def test_mrr(self):
        relevant = ["docA"]
        # Rank 1
        self.assertAlmostEqual(compute_mrr(["docA", "docB"], relevant), 1.0)
        # Rank 2
        self.assertAlmostEqual(compute_mrr(["docB", "docA"], relevant), 0.5)
        # Rank 3
        self.assertAlmostEqual(compute_mrr(["docB", "docC", "docA"], relevant), 1.0 / 3.0, places=3)
        # Not found
        self.assertEqual(compute_mrr(["docB", "docC"], relevant), 0.0)

    def test_ndcg_at_k(self):
        relevant = ["d1", "d2"]
        # Ideal: d1 and d2 at ranks 1 and 2
        self.assertAlmostEqual(compute_ndcg_at_k(["d1", "d2", "d3"], relevant, k=3), 1.0)
        # Displaced: rank 2 and 3
        score = compute_ndcg_at_k(["d3", "d1", "d2"], relevant, k=3)
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)
        # None relevant
        self.assertEqual(compute_ndcg_at_k(["d3", "d4"], relevant, k=2), 0.0)

    def test_answer_correctness(self):
        score = compute_answer_correctness(
            "ACME revenue was $42.8M in Q3 2024.",
            "ACME revenue was $42.8M in Q3 2024.",
        )
        self.assertEqual(score, 1.0)

        score2 = compute_answer_correctness(
            "Revenue reached $42.8M during Q3 2024.",
            "ACME revenue was $42.8M in Q3 2024.",
        )
        self.assertGreater(score2, 0.5)

        score3 = compute_answer_correctness(
            "Completely unrelated text about dogs.",
            "ACME revenue was $42.8M in Q3 2024.",
        )
        self.assertEqual(score3, 0.0)

    def test_faithfulness(self):
        context = "ACME Corporation reported $42.8 million in revenue for Q3 2024 with 18% operating margin."
        ans1 = ["In Q3 2024, ACME had $42.8 million in revenue and 18% margin."]
        self.assertEqual(compute_faithfulness(ans1, [context]), 1.0)

        ans2 = ["ACME had $42.8 million revenue and bought a rocket ship with space lasers and dinosaurs."]
        self.assertLess(compute_faithfulness(ans2, [context]), 1.0)

    def test_citation_metrics(self):
        metrics = compute_citation_metrics([1, 2], [1, 2])
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)

        metrics2 = compute_citation_metrics([1, 2, 3], [1, 2])
        self.assertAlmostEqual(metrics2["precision"], 2.0 / 3.0, places=3)
        self.assertEqual(metrics2["recall"], 1.0)

        metrics_empty = compute_citation_metrics([], [])
        self.assertEqual(metrics_empty["f1"], 1.0)

    def test_refusal_accuracy(self):
        # Refusal expected and predicted
        self.assertEqual(compute_refusal_accuracy(is_refusal_predicted=True, is_unanswerable_gold=True), 1.0)

        # Refusal expected but model answered (not refused)
        self.assertEqual(compute_refusal_accuracy(is_refusal_predicted=False, is_unanswerable_gold=True), 0.0)

        # Answerable question answered (not refused)
        self.assertEqual(compute_refusal_accuracy(is_refusal_predicted=False, is_unanswerable_gold=False), 1.0)

        # Answerable question falsely refused
        self.assertEqual(compute_refusal_accuracy(is_refusal_predicted=True, is_unanswerable_gold=False), 0.0)


class TestEvaluationDataset(unittest.TestCase):
    def test_corpus_count_and_metadata(self):
        corpus = get_evaluation_corpus()
        self.assertEqual(len(corpus), 25)
        for doc in corpus:
            self.assertIsNotNone(doc.id)
            self.assertIsNotNone(doc.filename)
            self.assertIsNotNone(doc.category)
            self.assertGreater(len(doc.pages), 0)

    def test_questions_count_and_categories(self):
        questions = get_evaluation_questions()
        self.assertEqual(len(questions), 100)

        direct = [q for q in questions if q.category == "direct"]
        table = [q for q in questions if q.category == "table"]
        multi_doc = [q for q in questions if q.category == "multi_doc"]
        unanswerable = [q for q in questions if q.category == "unanswerable"]

        self.assertEqual(len(direct), 35)
        self.assertEqual(len(table), 25)
        self.assertEqual(len(multi_doc), 25)
        self.assertEqual(len(unanswerable), 15)

    def test_questions_structure(self):
        for q in get_evaluation_questions():
            self.assertIsNotNone(q.id)
            self.assertIsNotNone(q.question)
            self.assertGreater(len(q.question), 5)
            self.assertIn(q.category, {"direct", "table", "multi_doc", "unanswerable"})
            if not q.is_answerable:
                self.assertEqual(len(q.evidence_doc_ids), 0)
            else:
                self.assertGreater(len(q.evidence_doc_ids), 0)
                self.assertIsNotNone(q.gold_answer)


if __name__ == "__main__":
    unittest.main()
