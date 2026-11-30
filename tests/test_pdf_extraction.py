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


if __name__ == "__main__":
    unittest.main()
