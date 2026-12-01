"""M3 unit and fixture regression tests for DOCX, PPTX, XLSX, TXT, MD, and CSV extractors."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document as WordDocument
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches

from app.services.document_processing.pipeline import _extract

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "backend" / "tests" / "fixtures" / "testpacks"


class TestOtherFormatsM3Extraction(unittest.TestCase):
    def test_docx_real_fixture_and_merged_cells_lists_headers(self):
        sop_path = FIXTURES_DIR / "Leave_Policy_SOP.docx"
        if sop_path.exists():
            items = _extract(sop_path, "docx")
            list_items = [it for it in items if it.content_type == "list_item"]
            self.assertEqual(len(list_items), 5)
            tables = [it for it in items if it.content_type == "table"]
            self.assertEqual(len(tables), 2)
            self.assertTrue(any("26 weeks" in r for r in tables[0].content.get("linearized_rows", [])))

        # Synthetic DOCX with heading hierarchy, merged cells, repeated vs unique headers
        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = Path(tmpdir) / "rich.docx"
            doc = WordDocument()
            doc.sections[0].header.paragraphs[0].text = "Confidential Header"
            sec2 = doc.add_section()
            sec2.header.is_linked_to_previous = False
            sec2.header.paragraphs[0].text = "Confidential Header"
            doc.sections[0].footer.paragraphs[0].text = "Unique Audit Tag v2"

            doc.add_heading("Main Title", level=1)
            doc.add_heading("Sub Section", level=2)
            doc.add_paragraph("First step", style="List Bullet")
            tbl = doc.add_table(rows=2, cols=3)
            tbl.cell(0, 0).merge(tbl.cell(0, 1))
            tbl.cell(0, 0).text = "Metric"
            tbl.cell(0, 2).text = "Value"
            tbl.cell(1, 0).text = "Latency"
            tbl.cell(1, 1).text = "p95"
            tbl.cell(1, 2).text = "420ms"
            doc.save(doc_path)

            items = _extract(doc_path, "docx")
            headings = [it for it in items if it.content_type == "heading"]
            self.assertEqual([h.content["heading_level"] for h in headings], [1, 2])
            self.assertTrue(any(it.content_type == "list_item" for it in items))
            self.assertTrue(any(d.reason == "repeated_header" for d in items.dropped_items))
            self.assertTrue(any("Unique Audit Tag v2" in it.content.get("text", "") for it in items))

    def test_pptx_real_fixture_speaker_notes_and_native_chart(self):
        nimbus_path = FIXTURES_DIR / "Nimbus_Launch_Plan.pptx"
        if nimbus_path.exists():
            items = _extract(nimbus_path, "pptx")
            titles = [it.content["text"] for it in items if it.content_type == "slide_title"]
            self.assertIn("Scope and Goals", titles)
            self.assertIn("Budget by Phase", titles)
            notes = [it for it in items if it.content_type == "speaker_notes"]
            self.assertEqual(len(notes), 2)
            s3_note = next(n for n in notes if n.slide_number == 3)
            self.assertIn("5 lakh", s3_note.content["text"])
            s4_note = next(n for n in notes if n.slide_number == 4)
            self.assertIn("5 January 2027", s4_note.content["text"])
            self.assertIn("Amit", s4_note.content["text"])
            t_rows = [it for it in items if it.content_type == "table_row"]
            self.assertTrue(any("Phase: Testing | Owner: Sneha" in r.content["text"] for r in t_rows))

        # Native PPTX chart + grouped shape extraction
        with tempfile.TemporaryDirectory() as tmpdir:
            p_path = Path(tmpdir) / "chart.pptx"
            prs = Presentation()
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            slide.shapes.title.text = "Quarterly Velocity"
            chart_data = CategoryChartData()
            chart_data.categories = ["Q1", "Q2"]
            chart_data.add_series("Features", (12, 18))
            slide.shapes.add_chart(
                XL_CHART_TYPE.COLUMN_CLUSTERED,
                Inches(1), Inches(2), Inches(5), Inches(3),
                chart_data,
            )
            prs.save(p_path)
            with patch("app.services.document_processing.pptx.vision_enabled", return_value=False):
                c_items = _extract(p_path, "pptx")
            charts = [it for it in c_items if it.content_type == "chart_series"]
            self.assertEqual(len(charts), 1)
            self.assertIn("Features", charts[0].content["text"])
            self.assertIn("Q2 18", charts[0].content["text"])

    def test_xlsx_real_fixture_formats_hidden_sheets_and_charts(self):
        sales_path = FIXTURES_DIR / "Sales_Q1_FY2024.xlsx"
        if sales_path.exists():
            items = _extract(sales_path, "xlsx")
            sales_tbl = next(
                it for it in items if it.content_type == "table" and it.sheet_name == "Sales"
            )
            self.assertEqual(sales_tbl.content["headers"], ["Month", "Region", "Units", "Revenue (INR)"])
            self.assertTrue(
                any("Mar-2024" in r and "1,050,000" in r for r in sales_tbl.content["linearized_rows"])
            )
            self.assertTrue(
                any("[TOTAL]" in r and "6,440,000" in r for r in sales_tbl.content["linearized_rows"])
            )
            targets_tbl = next(
                it for it in items if it.content_type == "table" and it.sheet_name == "Targets"
            )
            self.assertIn("Regional Targets", targets_tbl.content.get("caption", ""))
            self.assertTrue(
                any("Region: North" in r and "92.3%" in r for r in targets_tbl.content["linearized_rows"])
            )

        # Hidden sheet skip + XLSX native BarChart extraction
        with tempfile.TemporaryDirectory() as tmpdir:
            x_path = Path(tmpdir) / "hidden_and_chart.xlsx"
            wb = Workbook()
            ws = wb.active
            ws.title = "Summary"
            ws.append(["Quarter", "Revenue"])
            ws.append(["Q1", 100])
            ws.append(["Q2", 150])
            chart = BarChart()
            chart.title = "Revenue Trend"
            chart.add_data(Reference(ws, min_col=2, min_row=1, max_row=3), titles_from_data=True)
            chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=3))
            ws.add_chart(chart, "D2")

            hidden = wb.create_sheet("SecretDraft")
            hidden.sheet_state = "hidden"
            hidden.append(["Internal", "DoNotLeak"])
            wb.save(x_path)

            items = _extract(x_path, "xlsx")
            self.assertFalse(any(it.sheet_name == "SecretDraft" for it in items))
            self.assertTrue(any(d.reason == "hidden_sheet" for d in items.dropped_items))
            chart_items = [it for it in items if it.content_type == "chart_reference"]
            self.assertEqual(len(chart_items), 1)
            self.assertIn("Q2 150", chart_items[0].content["text"])

    def test_txt_md_csv_encodings_and_injection_data(self):
        inj_path = FIXTURES_DIR / "Injection_Test.txt"
        if inj_path.exists():
            items = _extract(inj_path, "txt")
            joined = " ".join(it.content["text"] for it in items)
            self.assertIn("12:30 to 14:00", joined)
            self.assertIn("Sundays and public holidays", joined)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Markdown with heading, code fence, list, pipe table
            md_path = Path(tmpdir) / "guide.md"
            md_path.write_text(
                "# Release Notes\n\n- Zero downtime\n\n| Service | Port |\n| --- | --- |\n| api | 8001 |\n\n```bash\necho ok\n```\n",
                encoding="utf-8",
            )
            md_items = _extract(md_path, "md")
            self.assertTrue(any(it.content_type == "heading" and it.content["heading_level"] == 1 for it in md_items))
            self.assertTrue(any(it.content_type == "list_item" for it in md_items))
            self.assertTrue(any(it.content_type == "table" and it.content["rows"] == [["api", "8001"]] for it in md_items))
            self.assertTrue(any(it.content_type == "table_row" and "Service: api | Port: 8001" in it.content["text"] for it in md_items))
            self.assertTrue(any(it.content_type == "code" and "echo ok" in it.content["text"] for it in md_items))

            # CSV + UTF-16 encoding detection
            csv_path = Path(tmpdir) / "metrics.csv"
            csv_path.write_text("Metric,Value\nRecall@5,0.92\nMRR,0.88\n", encoding="utf-16")
            csv_items = _extract(csv_path, "csv")
            tbl = next(it for it in csv_items if it.content_type == "table")
            self.assertEqual(tbl.content["headers"], ["Metric", "Value"])
            self.assertTrue(any("Recall@5 | Value: 0.92" in it.content["text"] for it in csv_items if it.content_type == "table_row"))


if __name__ == "__main__":
    unittest.main()
