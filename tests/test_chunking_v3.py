"""M4 unit tests for aliases, hierarchical_v3 chunking, and hybrid simple+english sparse SQL."""
import unittest
import uuid

from sqlalchemy.dialects import postgresql
from unittest.mock import Mock

from app.models import Chunk
from app.models.processing import DocumentContent
from app.services.chunking.aliases import (
    build_aliased_text,
    expand_search_aliases,
    normalize_query_with_aliases,
)
from app.services.chunking.chunker import STRATEGY_NAME, chunk_document_content
from app.services.retrieval import search_chunks_sparse


def _item(
    doc_id: uuid.UUID,
    order: int,
    ctype: str,
    content: dict,
    *,
    page: int | None = 1,
    slide: int | None = None,
    sheet: str | None = None,
    cell: str | None = None,
) -> DocumentContent:
    return DocumentContent(
        id=uuid.uuid4(),
        document_id=doc_id,
        content_type=ctype,
        content=content,
        page_number=page,
        slide_number=slide,
        sheet_name=sheet,
        cell_reference=cell,
        content_order=order,
        source={"parser": "test"},
    )


class TestM4ChunkingAndAliases(unittest.TestCase):
    def test_strategy_version_bumped_to_v3(self):
        self.assertEqual(STRATEGY_NAME, "hierarchical_v3")

    def test_search_alias_expansion(self):
        aliases = expand_search_aliases(
            "FY2024 ROE 32.1%, workforce 3,17,240, CSR ₹577 cr, training cost 3.3 x 10^18, scale 1/√d_k in Mar-2024"
        )
        joined = " ".join(aliases)
        self.assertIn("317240", joined)
        self.assertIn("FY24", joined)
        self.assertIn("2023-24", joined)
        self.assertIn("3.3e18", joined)
        self.assertIn("1e18", joined)
        self.assertIn("INR", joined)
        self.assertIn("rupee", joined)
        self.assertIn("crore", joined)
        self.assertIn("percent", joined)
        self.assertIn("sqrt", joined)
        self.assertIn("dk", joined)
        self.assertIn("March 2024", joined)

        q_norm = normalize_query_with_aliases("employees 3,17,240 in FY2024")
        self.assertIn("317240", q_norm)
        self.assertIn("FY24", q_norm)

    def test_atomic_kpi_chart_speaker_notes_and_table_parents(self):
        doc_id = uuid.uuid4()
        items = [
            _item(doc_id, 1, "slide_title", {"text": "Financials", "heading_level": 1}, page=None, slide=3),
            _item(doc_id, 2, "kpi", {"text": "Return On Equity (ROE): 32.1%"}, page=3, slide=None),
            _item(doc_id, 3, "chart_series", {"text": "Dividend per share (In ₹): 2022 31.0; 2024 46.0"}, page=3, slide=None),
            _item(
                doc_id,
                4,
                "table",
                {
                    "caption": "Regional Sales",
                    "headers": ["Region", "Revenue (INR)"],
                    "rows": [["West", "1,050,000"], ["North", "630,000"]],
                    "linearized_rows": ["Region: West | Revenue (INR): 1,050,000", "Region: North | Revenue (INR): 630,000"],
                },
                page=None,
                slide=3,
            ),
            _item(doc_id, 5, "speaker_notes", {"text": "Slide 3 (Financials) speaker notes: Contingency reserve 5 lakh"}, page=None, slide=3),
            _item(doc_id, 6, "footnote", {"text": "*Equal contribution across all authors."}, page=1, slide=None),
        ]

        chunks = chunk_document_content(items, document_title="Report.pptx", include_parents=True)
        kpis = [c for c in chunks if c["content_type"] == "kpi"]
        charts = [c for c in chunks if c["content_type"] == "chart_series"]
        notes = [c for c in chunks if c["content_type"] == "speaker_notes"]
        t_rows = [c for c in chunks if c["content_type"] == "table_row" and not c["is_parent"]]
        t_parents = [c for c in chunks if c["content_type"] == "table_parent" and c["is_parent"]]
        fns = [c for c in chunks if c["content_type"] == "footnote"]

        self.assertEqual(len(kpis), 1)
        self.assertIn("percent", kpis[0]["embed_text"])
        self.assertEqual(len(charts), 1)
        self.assertIn("INR", charts[0]["embed_text"])
        self.assertEqual(len(notes), 1)
        self.assertIn("5 lakh", notes[0]["text"])
        self.assertEqual(notes[0]["page_start"], 3)
        self.assertEqual(len(t_parents), 1)
        self.assertEqual(len(t_rows), 2)
        self.assertEqual(t_rows[0]["parent_chunk_id"], t_parents[0]["id"])
        self.assertIn("1050000", t_rows[0]["embed_text"])
        # Unattached footnote excluded from embed_text
        self.assertEqual(len(fns), 1)
        self.assertEqual(fns[0]["embed_text"], "")

    def test_inline_equation_alias_preserved_in_embed_text(self):
        doc_id = uuid.uuid4()
        items = [
            _item(doc_id, 1, "heading", {"text": "3.2.1 Scaled Dot-Product Attention", "heading_level": 3}),
            _item(doc_id, 2, "paragraph", {"text": "We compute dot products divided by scaling factor:"}),
            _item(doc_id, 3, "equation", {"text": "Attention(Q,K,V) = softmax(QK^T / √d_k)V", "plain_text_alias": "Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V"}),
            _item(doc_id, 4, "paragraph", {"text": "For large d_k this prevents softmax from entering regions with tiny gradients."}),
        ]
        chunks = chunk_document_content(items, document_title="Attention.pdf", include_parents=False)
        self.assertEqual(len(chunks), 1)
        self.assertIn("[Page 1]", chunks[0]["embed_text"])
        self.assertIn("sqrt(d_k)", chunks[0]["embed_text"])
        self.assertIn("dk", chunks[0]["embed_text"])

    def test_sparse_query_uses_hybrid_simple_and_english_configs(self):
        db = Mock()
        db.execute.return_value.all.return_value = []
        search_chunks_sparse(db, "317240 revenue", allowed_document_ids=[uuid.uuid4()], limit=5)
        stmt = db.execute.call_args.args[0]
        sql = str(stmt.compile(dialect=postgresql.dialect()))
        self.assertIn("websearch_to_tsquery('simple'", sql)
        self.assertIn("websearch_to_tsquery('english'", sql)
        self.assertIn("document_chunks.tsv", sql)


if __name__ == "__main__":
    unittest.main()
