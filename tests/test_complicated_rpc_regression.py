"""Regression test: 'example of complicated RPC' retrieves Student / RollNo: 91 in top 3 and includes it in the answer."""
import sys
import unittest
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models.processing import DocumentContent
from app.services.chunking.chunker import chunk_document_content
from app.services.generation.gemini import GeminiGenerator


class ComplicatedRpcRegressionTests(unittest.TestCase):
    def test_chunker_preserves_l3_example_subheading_and_parent_grouping(self):
        doc_id = uuid.uuid4()
        items = [
            DocumentContent(
                id=uuid.uuid4(),
                document_id=doc_id,
                content_type="heading",
                content={"text": "Q5. What is RPC?", "heading_level": 1},
                page_number=8,
                content_order=1,
            ),
            DocumentContent(
                id=uuid.uuid4(),
                document_id=doc_id,
                content_type="heading",
                content={"text": "2. Complicated RPC", "heading_level": 2},
                page_number=8,
                content_order=2,
            ),
            DocumentContent(
                id=uuid.uuid4(),
                document_id=doc_id,
                content_type="paragraph",
                content={"text": "Complicated RPC means parameters are complex structures such as arrays or objects."},
                page_number=8,
                content_order=3,
            ),
            DocumentContent(
                id=uuid.uuid4(),
                document_id=doc_id,
                content_type="heading",
                content={"text": "Example", "heading_level": 2},
                page_number=8,
                content_order=4,
            ),
            DocumentContent(
                id=uuid.uuid4(),
                document_id=doc_id,
                content_type="paragraph",
                content={"text": 'Student = { Name: "Saif", RollNo: 91, Marks: [80, 75, 90] }'},
                page_number=8,
                content_order=5,
            ),
        ]

        all_chunks = chunk_document_content(items, document_title="MODULE 1.pdf", include_parents=True)
        parents = [c for c in all_chunks if c["is_parent"]]
        children = [c for c in all_chunks if not c["is_parent"]]

        # Definition and Student example share the same L2 parent section
        self.assertEqual(len(parents), 1)
        self.assertIn("Complicated RPC", parents[0]["text"])
        self.assertIn("RollNo: 91", parents[0]["text"])

        student_child = next(c for c in children if "RollNo: 91" in c["text"])
        self.assertEqual(student_child["section_path"], "Q5. What is RPC? > 2. Complicated RPC > Example")
        self.assertIn("2. Complicated RPC > Example", student_child["embed_text"])
        self.assertEqual(student_child["parent_chunk_id"], parents[0]["id"])

    def test_live_query_example_of_complicated_rpc_retrieves_student_top3_and_answers(self):
        from sqlalchemy import select
        from app.database.connection import SessionLocal
        from app.models.document import Document
        from app.services.retrieval.hybrid import HybridRetriever

        target_doc_id = uuid.UUID("aa083a6a-f117-4ed7-8652-cf2455cf3860")
        try:
            with SessionLocal() as db:
                doc = db.get(Document, target_doc_id)
        except Exception as err:
            self.skipTest(f"Live PostgreSQL unavailable: {err}")

        if doc is None:
            self.skipTest("Sample MODULE 1 document not present in local PostgreSQL.")

        query = "example of complicated RPC"
        gen = GeminiGenerator(max_retries=4, timeout_seconds=45.0)
        # Non-follow-up / standalone query must never be rewritten
        self.assertEqual(gen.rewrite_query(query, None), query)
        self.assertEqual(
            gen.rewrite_query(query, [{"role": "user", "content": "What is Java RMI?"}]),
            query,
        )

        retriever = HybridRetriever()
        with SessionLocal() as db:
            res = retriever.retrieve(
                db,
                query,
                allowed_document_ids=[target_doc_id],
                top_k=5,
            )

        top3 = res.results[:3]
        self.assertTrue(
            any("Student" in r.text and "RollNo: 91" in r.text for r in top3),
            f"Expected Student / RollNo: 91 chunk in top 3, got: {[r.text[:80] for r in top3]}",
        )

        sources = [
            {
                "chunk_id": str(r.chunk_id),
                "doc_id": str(r.doc_id),
                "document_filename": r.document_filename or "Document",
                "page_start": r.page_start,
                "text": r.text,
                "parent_text": r.parent_text,
            }
            for r in res.results[:5]
        ]
        answer_res = gen.generate(query, sources)
        self.assertFalse(answer_res.is_refusal)
        self.assertFalse(answer_res.degraded_mode)
        self.assertIn("Student", answer_res.answer)
        self.assertRegex(answer_res.answer, r"RollNo[*`]*\s*:\s*[*`]*\s*91\b")


if __name__ == "__main__":
    unittest.main()
