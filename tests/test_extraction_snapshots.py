"""M1 Snapshot, Diagnostic CLI, Failure Isolation, and Unified Element Model tests."""
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import pymupdf
from openpyxl import Workbook
from pptx import Presentation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.cli.inspect_doc import inspect_document
from app.models import Document, DocumentProcessing
from app.services.document_processing.base import (
    UNIFIED_CONTENT_TYPES,
    build_extraction_report,
    canonical_content_type,
)
from app.services.document_processing.pipeline import _extract, process_document
from tests.test_pipeline_indexing import FakeDatabase, FakeSession

FIXTURE_DIR = PROJECT_ROOT / "backend" / "tests" / "fixtures" / "testpacks"


class TestExtractionDiagnosticsAndSnapshots(unittest.TestCase):
    def test_unified_content_types_vocabulary_and_mapping(self):
        expected_vocab = {
            "heading",
            "paragraph",
            "list_item",
            "table",
            "table_row",
            "kpi",
            "chart_series",
            "equation",
            "code",
            "caption",
            "footnote",
            "figure",
            "figure_description",
            "speaker_notes",
        }
        self.assertEqual(UNIFIED_CONTENT_TYPES, expected_vocab)
        self.assertEqual(canonical_content_type("slide_title"), "heading")
        self.assertEqual(canonical_content_type("worksheet"), "heading")
        self.assertEqual(canonical_content_type("row"), "table_row")
        self.assertEqual(canonical_content_type("image_reference"), "figure")
        self.assertEqual(canonical_content_type("chart_reference"), "chart_series")

    def test_testpack_fixture_extraction_snapshots(self):
        fixtures = [
            ("1706.03762v7.pdf", "pdf", 40, 1),
            ("delivering-value.pdf", "pdf", 15, 0),
            ("MODULE 1 – INTRODUCTION TO DISTRIBUTED COMPUTING CONCEPTS.pdf", "pdf", 50, 0),
            ("Module 5 — Cloud Computing.pdf", "pdf", 25, 0),
            ("Leave_Policy_SOP.docx", "docx", 5, 1),
            ("Nimbus_Launch_Plan.pptx", "pptx", 5, 0),
            ("Sales_Q1_FY2024.xlsx", "xlsx", 10, 1),
            ("Injection_Test.txt", "txt", 1, 0),
        ]
        for filename, ftype, min_items, min_tables in fixtures:
            path = FIXTURE_DIR / filename
            if not path.exists():
                self.fail(f"Missing required testpack fixture: {path}")
            with self.subTest(fixture=filename):
                with patch("app.services.document_processing.vision.vision_enabled", return_value=False), \
                     patch("app.services.document_processing.pdf.vision_enabled", return_value=False):
                    items = _extract(path, ftype)
                report = build_extraction_report(items, file_type=ftype)
                self.assertGreaterEqual(report["total_items"], min_items)
                self.assertGreaterEqual(report["tables_count"], min_tables)
                self.assertIsInstance(report["counts_by_type"], dict)
                self.assertIsInstance(report["warnings"], list)

    def test_single_bad_pdf_page_isolated_and_other_pages_succeed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "two_pages.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page()
            p1.insert_text((72, 72), "Page 1 valid content.")
            p2 = doc.new_page()
            p2.insert_text((72, 72), "Page 2 valid content.")
            doc.save(pdf_path)
            doc.close()

            orig_extract_page = __import__(
                "app.services.document_processing.pdf", fromlist=["_extract_pdf_page"]
            )._extract_pdf_page

            def flaky_page(d, p, *, page_number, body_size, described_images, **kwargs):
                if page_number == 1:
                    raise RuntimeError("Simulated corrupt font stream on page 1")
                return orig_extract_page(
                    d,
                    p,
                    page_number=page_number,
                    body_size=body_size,
                    described_images=described_images,
                    **kwargs,
                )

            with patch("app.services.document_processing.pdf._extract_pdf_page", side_effect=flaky_page):
                items = _extract(pdf_path, "pdf")

            report = build_extraction_report(items, file_type="pdf")
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].page_number, 2)
            self.assertIn("Page 2 valid content.", items[0].content["text"])
            self.assertTrue(any("Page 1 skipped" in w for w in report["warnings"]))
            self.assertEqual(report["dropped_counts"].get("page_error"), 1)

    def test_single_bad_pptx_slide_and_xlsx_sheet_isolated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pptx_path = Path(tmpdir) / "two_slides.pptx"
            prs = Presentation()
            s1 = prs.slides.add_slide(prs.slide_layouts[5])
            s1.shapes.title.text = "Slide 1"
            s2 = prs.slides.add_slide(prs.slide_layouts[5])
            s2.shapes.title.text = "Slide 2"
            prs.save(pptx_path)

            orig_slide = __import__(
                "app.services.document_processing.pptx", fromlist=["_extract_pptx_slide"]
            )._extract_pptx_slide

            def flaky_slide(slide, *, slide_number, described_images, MSO_SHAPE_TYPE):
                if slide_number == 1:
                    raise ValueError("Corrupt XML shape on slide 1")
                return orig_slide(
                    slide,
                    slide_number=slide_number,
                    described_images=described_images,
                    MSO_SHAPE_TYPE=MSO_SHAPE_TYPE,
                )

            with patch("app.services.document_processing.pptx._extract_pptx_slide", side_effect=flaky_slide):
                p_items = _extract(pptx_path, "pptx")
            self.assertTrue(any(it.slide_number == 2 for it in p_items))
            self.assertTrue(any("Slide 1 skipped" in w for w in getattr(p_items, "warnings", [])))

            xlsx_path = Path(tmpdir) / "two_sheets.xlsx"
            wb = Workbook()
            ws1 = wb.active
            ws1.title = "BrokenSheet"
            ws1.append(["A", "B"])
            ws2 = wb.create_sheet("HealthySheet")
            ws2.append(["Metric", "Value"])
            ws2.append(["Revenue", 500])
            wb.save(xlsx_path)

            orig_sheet = __import__(
                "app.services.document_processing.xlsx", fromlist=["_extract_xlsx_sheet"]
            )._extract_xlsx_sheet

            def flaky_sheet(ws, *, get_column_letter, range_boundaries, described_images):
                if ws.title == "BrokenSheet":
                    raise RuntimeError("Malformed formula XML")
                return orig_sheet(
                    ws,
                    get_column_letter=get_column_letter,
                    range_boundaries=range_boundaries,
                    described_images=described_images,
                )

            with patch("app.services.document_processing.xlsx._extract_xlsx_sheet", side_effect=flaky_sheet):
                x_items = _extract(xlsx_path, "xlsx")
            self.assertTrue(any(it.sheet_name == "HealthySheet" for it in x_items))
            self.assertTrue(any("BrokenSheet" in w for w in getattr(x_items, "warnings", [])))

    def test_encrypted_pdf_and_empty_binary_fail_with_clear_error_message(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = Path(tmpdir) / "encrypted.pdf"
            doc = pymupdf.open()
            p = doc.new_page()
            p.insert_text((72, 72), "Secret content")
            doc.save(
                enc_path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw="secret123",
                owner_pw="owner123",
            )
            doc.close()

            fake_db = FakeDatabase()
            storage_dir = Path(tmpdir)
            doc_id = uuid.uuid4()
            stored_name = f"{doc_id}.pdf"
            (storage_dir / stored_name).write_bytes(enc_path.read_bytes())

            fake_db.documents[doc_id] = Document(
                id=doc_id,
                owner_id=uuid.uuid4(),
                filename="encrypted.pdf",
                stored_filename=stored_name,
                file_type="pdf",
                file_size=enc_path.stat().st_size,
                file_path=str(storage_dir / stored_name),
                status="uploaded",
            )
            fake_db.jobs[doc_id] = DocumentProcessing(
                document_id=doc_id,
                status="queued",
            )

            with (
                patch("app.services.document_processing.pipeline.STORAGE_DIR", storage_dir),
                patch(
                    "app.services.document_processing.pipeline.SessionLocal",
                    side_effect=lambda: FakeSession(fake_db),
                ),
            ):
                process_document(doc_id)

            self.assertEqual(fake_db.jobs[doc_id].status, "failed")
            self.assertIn("encrypted", fake_db.jobs[doc_id].error_message.lower())

            # Blank PDF with zero extractable elements also fails with clear error message
            blank_pdf = Path(tmpdir) / "blank_doc.pdf"
            bdoc = pymupdf.open()
            bdoc.new_page()
            bdoc.save(blank_pdf)
            bdoc.close()

            blank_id = uuid.uuid4()
            blank_stored = f"{blank_id}.pdf"
            (storage_dir / blank_stored).write_bytes(blank_pdf.read_bytes())
            fake_db.documents[blank_id] = Document(
                id=blank_id,
                owner_id=uuid.uuid4(),
                filename="blank_doc.pdf",
                stored_filename=blank_stored,
                file_type="pdf",
                file_size=blank_pdf.stat().st_size,
                file_path=str(storage_dir / blank_stored),
                status="uploaded",
            )
            fake_db.jobs[blank_id] = DocumentProcessing(
                document_id=blank_id,
                status="queued",
            )
            with (
                patch("app.services.document_processing.pipeline.STORAGE_DIR", storage_dir),
                patch(
                    "app.services.document_processing.pipeline.SessionLocal",
                    side_effect=lambda: FakeSession(fake_db),
                ),
            ):
                process_document(blank_id)

            self.assertEqual(fake_db.jobs[blank_id].status, "failed")
            self.assertIn("no extractable content", fake_db.jobs[blank_id].error_message.lower())

    def test_inspect_doc_cli_on_fixture_file(self):
        sample = FIXTURE_DIR / "Sales_Q1_FY2024.xlsx"
        payload = inspect_document(str(sample))
        self.assertEqual(payload["mode"], "file")
        self.assertGreater(payload["report"]["total_items"], 0)
        self.assertGreater(len(payload["elements"]), 0)
        self.assertIn("type", payload["elements"][0])
        self.assertIn("bbox", payload["elements"][0])
        self.assertIn("preview", payload["elements"][0])


if __name__ == "__main__":
    unittest.main()
