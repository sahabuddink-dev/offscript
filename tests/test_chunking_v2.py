"""Unit tests for Phase 2 hierarchical_v2 chunker."""
import unittest
import uuid

from app.models.processing import DocumentContent
from app.services.chunking.chunker import (
    MAX_REAL_TOKENS,
    PARENT_MAX_REAL_TOKENS,
    STRATEGY_NAME,
    chunk_document_content,
    count_real_tokens,
)


def _item(
    doc_id: uuid.UUID,
    order: int,
    ctype: str,
    content: dict,
    page: int = 1,
) -> DocumentContent:
    return DocumentContent(
        id=uuid.uuid4(),
        document_id=doc_id,
        content_type=ctype,
        content=content,
        page_number=page,
        content_order=order,
        source={"parser": "pymupdf"},
    )


class HierarchicalChunkerV2Tests(unittest.TestCase):
    def setUp(self):
        self.doc_id = uuid.uuid4()

    def test_no_chunk_exceeds_max_tokens_and_never_cuts_mid_sentence(self):
        # Create 25 sentences (~20 tokens each -> ~500 tokens total)
        sentences = [
            f"Distributed node {i} communicates over TCP/IP using reliable message passing protocols."
            for i in range(1, 26)
        ]
        items = [
            _item(self.doc_id, 1, "heading", {"text": "Q1. Distributed Systems", "heading_level": 1}),
            _item(self.doc_id, 2, "heading", {"text": "Definition", "heading_level": 2}),
            _item(self.doc_id, 3, "paragraph", {"text": " ".join(sentences)}),
        ]
        chunks = chunk_document_content(items, document_title="Module 1.pdf")
        self.assertGreaterEqual(len(chunks), 2)
        for ch in chunks:
            self.assertEqual(ch["strategy"], STRATEGY_NAME)
            self.assertLessEqual(ch["token_count_real"], MAX_REAL_TOKENS)
            self.assertEqual(ch["section_path"], "Q1. Distributed Systems > Definition")
            # Starts with capital letter and ends with sentence punctuation
            self.assertTrue(ch["text"][0].isupper(), f"Mid-sentence start: {ch['text'][:30]}")
            self.assertTrue(ch["text"].endswith("."), f"Mid-sentence end: {ch['text'][-30:]}")
            self.assertEqual(ch["has_noise_ratio"], 0.0)

    def test_no_chunk_crosses_level1_heading_boundary(self):
        items = [
            _item(self.doc_id, 1, "heading", {"text": "Q1. What is IPC?", "heading_level": 1}, page=1),
            _item(self.doc_id, 2, "paragraph", {"text": "IPC allows processes on different computers to exchange messages."}, page=1),
            _item(self.doc_id, 3, "heading", {"text": "Q2. What is RPC?", "heading_level": 1}, page=2),
            _item(self.doc_id, 4, "paragraph", {"text": "RPC allows a program to invoke a remote procedure as if it were local."}, page=2),
        ]
        chunks = chunk_document_content(items, document_title="Notes.pdf")
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["section_path"], "Q1. What is IPC?")
        self.assertNotIn("RPC", chunks[0]["text"])
        self.assertEqual(chunks[1]["section_path"], "Q2. What is RPC?")
        self.assertNotIn("IPC", chunks[1]["text"])

    def test_large_table_splits_by_rows_and_repeats_headers(self):
        rows = [[f"Model_{i}", f"Desc_{i}", f"Example_{i}"] for i in range(1, 13)]
        items = [
            _item(self.doc_id, 1, "heading", {"text": "Q3. Service Models", "heading_level": 1}),
            _item(
                self.doc_id,
                2,
                "table",
                {"headers": ["Model", "Description", "Example"], "rows": rows},
            ),
        ]
        chunks = chunk_document_content(items, document_title="Cloud.pdf")
        self.assertEqual(len(chunks), 2)  # 8 rows + 4 rows
        for ch in chunks:
            self.assertEqual(ch["content_type"], "table")
            self.assertIn("Model | Description | Example", ch["text"])
            self.assertLessEqual(ch["token_count_real"], MAX_REAL_TOKENS)

    def test_code_and_ascii_figure_handling(self):
        items = [
            _item(self.doc_id, 1, "heading", {"text": "Q5. Complicated RPC", "heading_level": 1}),
            _item(self.doc_id, 2, "code", {"text": 'Student = {\n  Name: "Saif",\n  Marks: [80, 75, 90]\n}'}),
            _item(self.doc_id, 3, "figure", {"text": "Client ----> Server", "is_ascii_diagram": True, "exclude_from_embed": True}),
            _item(self.doc_id, 4, "figure", {"text": "A ----> B", "is_ascii_diagram": True, "exclude_from_embed": True, "description": "Node A sends request to Node B."}),
        ]
        chunks = chunk_document_content(items, document_title="Module1.pdf")
        code_chunks = [c for c in chunks if c["content_type"] == "code"]
        fig_chunks = [c for c in chunks if c["content_type"] == "figure"]

        self.assertEqual(len(code_chunks), 1)
        self.assertIn("Marks: [80, 75, 90]", code_chunks[0]["text"])
        self.assertEqual(len(fig_chunks), 2)
        # Raw ASCII diagram without description has empty embed_text
        self.assertEqual(fig_chunks[0]["embed_text"], "")
        # Diagram with Gemini description uses description in embed_text
        self.assertIn("Node A sends request to Node B.", fig_chunks[1]["embed_text"])

    def test_parent_child_hierarchical_chunks(self):
        sentences = [
            f"Sentence number {i} explains distributed fault tolerance and replication strategies clearly."
            for i in range(1, 25)
        ]
        items = [
            _item(self.doc_id, 1, "heading", {"text": "Q2. Challenges", "heading_level": 1}),
            _item(self.doc_id, 2, "paragraph", {"text": " ".join(sentences)}),
        ]
        all_chunks = chunk_document_content(items, document_title="Module1.pdf", include_parents=True)
        parents = [c for c in all_chunks if c["is_parent"]]
        children = [c for c in all_chunks if not c["is_parent"]]

        self.assertEqual(len(parents), 1)
        self.assertGreaterEqual(len(children), 2)
        self.assertLessEqual(count_real_tokens(parents[0]["text"]), PARENT_MAX_REAL_TOKENS)
        for ch in children:
            self.assertEqual(ch["parent_chunk_id"], parents[0]["id"])

    def test_short_meaningful_ocr_preserved_while_noisy_ocr_filtered(self):
        items = [
            _item(self.doc_id, 1, "image_reference", {"reference": "pdf-image-1"}),
            _item(self.doc_id, 2, "ocr_text", {"text": "Invoice total is 4250 USD."}),
            _item(self.doc_id, 3, "ocr_text", {"text": "   "}),
            _item(self.doc_id, 4, "ocr_text", {"text": "!!! ### @@@ %%% ^^^ &&& ***"}),
        ]
        chunks = chunk_document_content(items, document_title="scanned.pdf")
        texts = [c["text"] for c in chunks]
        self.assertTrue(any("4250 USD" in t for t in texts))
        self.assertFalse(any("!!!" in t for t in texts))


if __name__ == "__main__":
    unittest.main()
