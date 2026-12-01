"""Unit tests for Phase 1 text cleaning utilities."""
import unittest

from app.services.document_processing.cleaner import (
    clean_extracted_text,
    normalize_span_text,
    strip_orphan_number_runs,
)


class TextCleanerTests(unittest.TestCase):
    def test_removes_standalone_bullet_glyphs(self):
        raw = "●\n●\n●\n●\nA Distributed System is a collection of nodes."
        cleaned = clean_extracted_text(raw)
        self.assertEqual(cleaned, "A Distributed System is a collection of nodes.")
        self.assertNotIn("●", cleaned)

    def test_removes_bullet_clusters_and_keeps_text(self):
        raw = "● ● ● ● Resource Sharing: Hardware and data can be shared."
        cleaned = clean_extracted_text(raw)
        self.assertEqual(cleaned, "Resource Sharing: Hardware and data can be shared.")

    def test_removes_orphan_list_number_runs_but_keeps_real_items(self):
        # Orphan runs like "1. 2. 3. 4. 5. 6. 7." or "For 3. 4. 5. 6. 7. example"
        self.assertEqual(strip_orphan_number_runs("1. 2. 3. 4. 5. 6. 7."), "")
        self.assertEqual(
            strip_orphan_number_runs("For 3. 4. 5. 6. 7. example, BitTorrent."),
            "For example, BitTorrent.",
        )

        # Standalone orphan lines
        raw = "1.\n2.\n3.\n1. Definition\nIPC allows processes to communicate."
        cleaned = clean_extracted_text(raw)
        self.assertIn("1. Definition", cleaned)
        self.assertNotIn("2.", cleaned)
        self.assertNotIn("3.", cleaned)

    def test_fixes_hyphenation_and_broken_line_joins(self):
        raw = "Different types of computers, oper-\nating systems and net-\nworks can work together."
        cleaned = clean_extracted_text(raw)
        self.assertEqual(
            cleaned,
            "Different types of computers, operating systems and networks can work together.",
        )

    def test_normalizes_unicode_and_whitespace(self):
        raw = "Cloud\u00a0Computing\u200b   provides\t\ton-demand\ufeff  resources."
        cleaned = clean_extracted_text(raw)
        self.assertEqual(cleaned, "Cloud Computing provides on-demand resources.")

    def test_preserves_line_breaks_for_code_and_diagrams(self):
        raw = "Client\n  |\n  | Complex Parameters\n  v\nClient Stub"
        cleaned = clean_extracted_text(raw, preserve_line_breaks=True)
        self.assertEqual(cleaned, raw)

    def test_ligatures_soft_hyphen_and_rupee_foradian(self):
        self.assertEqual(
            clean_extracted_text("e\ufb03cient \ufb01gures o\ufb00er \ufb02exibility"),
            "efficient figures offer flexibility",
        )
        self.assertEqual(
            clean_extracted_text("multi\u00admodal ∗ notation"),
            "multimodal * notation",
        )
        self.assertEqual(normalize_span_text("`50,638 cr", "RupeeForadian"), "₹50,638 cr")
        self.assertEqual(normalize_span_text("`hello`", "Helvetica"), "`hello`")


if __name__ == "__main__":
    unittest.main()
