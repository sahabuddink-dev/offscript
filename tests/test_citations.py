"""Unit tests for Citation Resolver and Verifier (Module 5)."""
import unittest
import uuid

from app.services.citations.resolver import (
    ResolvedCitation,
    parse_citation_indices,
    resolve_citations,
)
from app.services.citations.verifier import (
    CitationVerificationResult,
    VerifiedClaim,
    verify_claims_against_citations,
)
from app.services.generation.gemini import GenerationClaim


class TestCitationResolver(unittest.TestCase):
    def test_parse_citation_indices(self):
        # Single citation
        self.assertEqual(parse_citation_indices("Revenue was $42M [S1]."), [1])

        # Multiple comma-separated citations
        self.assertEqual(parse_citation_indices("Multi-source fact [S1, S2, S3]."), [1, 2, 3])

        # Consecutive brackets
        self.assertEqual(parse_citation_indices("Fact with adjacent citations [S1][S2]."), [1, 2])

        # Duplicate citations
        self.assertEqual(parse_citation_indices("Repeated [S1] and again [S1]."), [1])

        # No citations
        self.assertEqual(parse_citation_indices("No brackets here."), [])

    def test_ignores_bracketed_number_arrays_and_out_of_range_markers(self):
        text = "Student Marks: [80, 75, 90] and RollNo 91 [S1]. Also [S99] out of range."
        self.assertEqual(parse_citation_indices(text), [1, 99])
        doc_id = uuid.uuid4()
        resolved = resolve_citations(
            parse_citation_indices(text),
            [
                {
                    "doc_id": str(doc_id),
                    "document_filename": "module1.pdf",
                    "text": "Student = { Name: 'Saif', RollNo: 91, Marks: [80, 75, 90] }",
                }
            ],
        )
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0].citation_index, 1)
        d = resolved[0].to_dict()
        self.assertIn("Marks: [80, 75, 90]", d["evidence_snippet"])
        self.assertEqual(d["snippet"], d["evidence_snippet"])

    def test_resolve_citations_to_chunks(self):
        chunk1_id = uuid.uuid4()
        doc1_id = uuid.uuid4()
        retrieved_chunks = [
            {
                "chunk_id": str(chunk1_id),
                "doc_id": str(doc1_id),
                "document_filename": "Q3_Report.pdf",
                "page_start": 4,
                "page_end": 4,
                "section_path": "Financials > Revenue",
                "content_type": "paragraph",
                "text": "Total revenue for the third quarter reached $42.8 million, up 14% year over year.",
                "element_ids": [str(uuid.uuid4())],
                "score": 0.94,
            },
            {
                "chunk_id": str(uuid.uuid4()),
                "doc_id": str(uuid.uuid4()),
                "document_filename": "Security_Guide.docx",
                "page_start": 2,
                "content_type": "table",
                "text": "Table 1: Password policy requires 14 characters and biometric MFA.",
                "element_ids": [str(uuid.uuid4())],
                "score": 0.88,
            },
        ]

        resolved = resolve_citations([1, 2], retrieved_chunks)
        self.assertEqual(len(resolved), 2)

        r1 = resolved[0]
        self.assertEqual(r1.citation_index, 1)
        self.assertEqual(r1.document_filename, "Q3_Report.pdf")
        self.assertEqual(r1.page_start, 4)
        self.assertEqual(r1.section_path, "Financials > Revenue")
        self.assertEqual(len(r1.element_ids), 1)
        self.assertIn("$42.8 million", r1.evidence_snippet)

        r2 = resolved[1]
        self.assertEqual(r2.citation_index, 2)
        self.assertEqual(r2.content_type, "table")

    def test_resolve_out_of_bounds_citation(self):
        retrieved = [{"doc_id": str(uuid.uuid4()), "document_filename": "doc.pdf", "text": "only one doc"}]
        # Index 5 is out of bounds for a 1-element list
        resolved = resolve_citations([5], retrieved)
        self.assertEqual(len(resolved), 0)


class TestCitationVerifier(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "chunk_id": str(uuid.uuid4()),
                "doc_id": str(uuid.uuid4()),
                "document_filename": "Report.pdf",
                "page_start": 1,
                "text": "In 2024, ACME Corp recorded total revenue of $42.8M and 18% operating margin.",
            },
            {
                "chunk_id": str(uuid.uuid4()),
                "doc_id": str(uuid.uuid4()),
                "document_filename": "Policy.pdf",
                "page_start": 3,
                "text": "All employees must complete mandatory security training within 30 days of hiring.",
            },
        ]

    def test_fully_supported_claim(self):
        claims = [
            GenerationClaim(
                text="ACME Corp recorded $42.8M revenue with 18% operating margin in 2024.",
                citation_indices=[1],
            )
        ]
        result = verify_claims_against_citations(claims, self.chunks)
        self.assertEqual(result.overall_status, "verified")
        self.assertTrue(result.verified_claims[0].is_supported)
        self.assertEqual(result.verified_claims[0].status, "verified")
        self.assertEqual(len(result.verified_claims[0].unsupported_numbers), 0)

    def test_numerical_mismatch_flagged(self):
        # Claim asserts $50M and 25%, but source chunk only has $42.8M and 18%
        claims = [
            GenerationClaim(
                text="ACME Corp reported $50M revenue and a 25% margin in 2024.",
                citation_indices=[1],
            )
        ]
        result = verify_claims_against_citations(claims, self.chunks)
        self.assertTrue(result.has_numerical_hallucination)
        self.assertEqual(result.overall_status, "unsupported")
        self.assertFalse(result.verified_claims[0].is_supported)
        self.assertEqual(result.verified_claims[0].status, "unsupported_numbers")
        self.assertTrue(
            any("50" in n or "25" in n for n in result.verified_claims[0].unsupported_numbers)
        )

    def test_uncited_claim_marked_unsupported(self):
        claims = [
            GenerationClaim(
                text="The company plans to build an underwater data center.",
                citation_indices=[],
            )
        ]
        result = verify_claims_against_citations(claims, self.chunks)
        self.assertEqual(result.overall_status, "unsupported")
        self.assertFalse(result.verified_claims[0].is_supported)
        self.assertEqual(result.verified_claims[0].status, "unsupported")


if __name__ == "__main__":
    unittest.main()
