"""Unit tests for Phase 1 structure-preserving PDF extraction."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from app.services.document_processing.pdf import extract_pdf


class PdfExtractionPhase1Tests(unittest.TestCase):
    def test_qa_headings_cleaning_and_code_detection(self):
        doc = pymupdf.open()
        page = doc.new_page()

        # Large Q1 heading
        page.insert_text((50, 60), "Q1. What is RPC?", fontsize=17)
        # L2 label
        page.insert_text((50, 90), "Definition", fontsize=14)
        # Bullet glyph noise + body text
        page.insert_text((50, 115), "●", fontsize=9)
        page.insert_text((50, 130), "RPC allows calling remote procedures.", fontsize=11)
        # List item
        page.insert_text((50, 155), "1. Marshalling packs arguments.", fontsize=11)
        # Monospace code block
        page.insert_text((50, 185), "Student = {", fontname="cour", fontsize=11)
        page.insert_text((50, 200), '  Name: "Saif",', fontname="cour", fontsize=11)
        page.insert_text((50, 215), "  Marks: [80, 75, 90]", fontname="cour", fontsize=11)
        page.insert_text((50, 230), "}", fontname="cour", fontsize=11)

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "notes.pdf"
            doc.save(pdf_path)
            doc.close()

            with patch("app.services.document_processing.pdf.vision_enabled", return_value=False):
                items = extract_pdf(pdf_path)

        types = [it.content_type for it in items]
        self.assertIn("heading", types)
        self.assertIn("paragraph", types)
        self.assertIn("list_item", types)
        self.assertIn("code", types)

        headings = [it for it in items if it.content_type == "heading"]
        q1 = next(h for h in headings if "Q1." in h.content["text"])
        self.assertEqual(q1.content["heading_level"], 1)

        defn = next(h for h in headings if h.content["text"] == "Definition")
        self.assertEqual(defn.content["heading_level"], 2)

        for it in items:
            txt = it.content.get("text", "")
            self.assertNotIn("●", txt)

        code_items = [it for it in items if it.content_type == "code"]
        self.assertEqual(len(code_items), 1)
        self.assertIn("Marks: [80, 75, 90]", code_items[0].content["text"])

    def test_ascii_diagram_tagged_as_figure_with_optional_gemini_description(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 60), "Diagram", fontsize=14)
        page.insert_text((50, 90), "Client ----> Server", fontname="cour", fontsize=11)
        page.insert_text((50, 105), "Client <---- Server", fontname="cour", fontsize=11)

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "diagram.pdf"
            doc.save(pdf_path)
            doc.close()

            with (
                patch("app.services.document_processing.pdf.vision_enabled", return_value=True),
                patch(
                    "app.services.document_processing.pdf.describe_ascii_diagram",
                    return_value="Client sends a request to Server and receives a response.",
                ),
            ):
                items = extract_pdf(pdf_path)

        figures = [it for it in items if it.content_type == "figure"]
        self.assertEqual(len(figures), 1)
        self.assertTrue(figures[0].content["is_ascii_diagram"])
        self.assertTrue(figures[0].content["exclude_from_embed"])
        self.assertEqual(
            figures[0].content["description"],
            "Client sends a request to Server and receives a response.",
        )

    def test_scanned_page_triggers_ocr_fallback(self):
        # Create a 10x10 PNG image in memory using PyMuPDF Pixmap
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        pix.set_rect(pix.irect, (200, 200, 200))
        img_bytes = pix.tobytes("png")

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(50, 50, 250, 250), stream=img_bytes)

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "scanned.pdf"
            doc.save(pdf_path)
            doc.close()

            fake_ocr = [
                {
                    "text": "Scanned Distributed Systems Notes",
                    "confidence": 0.96,
                    "bounding_box": [[10, 10], [200, 10], [200, 40], [10, 40]],
                }
            ]
            with (
                patch("app.services.document_processing.pdf.vision_enabled", return_value=False),
                patch("app.services.document_processing.pdf.recognize_page", return_value=fake_ocr) as mock_ocr,
            ):
                items = extract_pdf(pdf_path)

        mock_ocr.assert_called_once()
        ocr_items = [it for it in items if it.content_type == "ocr_text"]
        self.assertEqual(len(ocr_items), 1)
        self.assertEqual(ocr_items[0].content["text"], "Scanned Distributed Systems Notes")

    def test_noise_filters_author_exclusions_and_equations(self):
        doc = pymupdf.open()
        for page_num in (1, 2):
            page = doc.new_page(width=612, height=792)
            # Repeated top header across both pages
            page.insert_text((72, 28), "Quarterly Engineering Report", fontsize=9)
            # Isolated bottom bare page number
            page.insert_text((300, 760), str(page_num), fontsize=9)
            if page_num == 1:
                page.insert_text((72, 90), "Main Architecture Spec", fontsize=18)
                page.insert_text((72, 120), "Jane Doe* Example Lab", fontsize=12)
                page.insert_text((72, 145), "1 Introduction", fontsize=13)
                page.insert_text((72, 170), "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))", fontsize=11)
            else:
                page.insert_text((72, 90), "2 Details", fontsize=13)
                page.insert_text((72, 115), "Regular body text with multi\u00admodal scaling.", fontsize=11)

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "noise.pdf"
            doc.save(pdf_path)
            doc.close()
            with patch("app.services.document_processing.pdf.vision_enabled", return_value=False):
                items = extract_pdf(pdf_path)

        heading_texts = [it.content["text"] for it in items if it.content_type == "heading"]
        self.assertIn("Main Architecture Spec", heading_texts)
        self.assertIn("1 Introduction", heading_texts)
        self.assertNotIn("Jane Doe* Example Lab", heading_texts)

        all_text = " ".join(it.content.get("text", "") for it in items)
        self.assertNotIn("Quarterly Engineering Report", all_text)
        self.assertIn("multi-modal scaling", all_text)

        reasons = {d.reason for d in items.dropped_items}
        self.assertIn("repeated_header", reasons)
        self.assertIn("bare_page_number", reasons)

        eq_items = [it for it in items if it.content_type == "equation"]
        self.assertEqual(len(eq_items), 1)
        self.assertIn("sqrt(d_k)", eq_items[0].content.get("plain_text_alias", ""))

    def test_m2_real_fixtures_arxiv_and_infosys(self):
        fixtures_dir = Path(__file__).resolve().parents[1] / "backend" / "tests" / "fixtures" / "testpacks"
        arxiv_pdf = fixtures_dir / "1706.03762v7.pdf"
        infosys_pdf = fixtures_dir / "delivering-value.pdf"

        if arxiv_pdf.exists():
            with patch("app.services.document_processing.pdf.vision_enabled", return_value=False):
                arxiv_items = extract_pdf(arxiv_pdf)
            reasons = {d.reason for d in arxiv_items.dropped_items}
            self.assertIn("rotated_vertical", reasons)
            self.assertIn("bare_page_number", reasons)

            headings = [it.content["text"] for it in arxiv_items if it.content_type == "heading"]
            self.assertIn("1 Introduction", headings)
            self.assertFalse(any("Ashish Vaswani" in h for h in headings))
            self.assertFalse(any("arXiv:" in h for h in headings))

            tables = [it for it in arxiv_items if it.content_type == "table"]
            self.assertEqual(len(tables), 4)
            for tbl in tables:
                self.assertNotIn("Col1:", tbl.content.get("text", "") or str(tbl.content))

            t2 = next(t for t in tables if "Table 2:" in t.content.get("caption", ""))
            self.assertIn("Model", t2.content["headers"])
            self.assertIn("BLEU > EN-DE", t2.content["header_hierarchy"])
            self.assertIn("BLEU > EN-FR", t2.content["header_hierarchy"])
            convs2s = next(r for r in t2.content["rows"] if "ConvS2S Ensemble" in r[0])
            self.assertEqual(convs2s[1], "26.36")
            self.assertEqual(convs2s[2], "41.29")
            base_row = next(r for r in t2.content["rows"] if "Transformer (base model)" in r[0])
            self.assertIn("3.3 x 10^18", base_row[3])

        if infosys_pdf.exists():
            with patch("app.services.document_processing.pdf.vision_enabled", return_value=False):
                infy_items = extract_pdf(infosys_pdf)
            self.assertEqual(sum(1 for it in infy_items if it.content_type == "table"), 0)

            charts = [it.content["text"] for it in infy_items if it.content_type == "chart_series"]
            self.assertEqual(len(charts), 6)
            self.assertTrue(any("Dividend per share" in c and "46.0(1)" in c for c in charts))
            self.assertTrue(any("Return on equity" in c and "32.1" in c for c in charts))

            kpis = [it.content["text"] for it in infy_items if it.content_type == "kpi"]
            self.assertTrue(any("32.1%" in k and "ROE" in k for k in kpis))
            self.assertTrue(any("₹50,638 cr" in k for k in kpis))
            self.assertTrue(any("special dividend of ₹8.00 per share" in k for k in kpis))


if __name__ == "__main__":
    unittest.main()
