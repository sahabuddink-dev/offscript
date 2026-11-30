"""Citation verifier: check claim support, numbers, dates, and percentages."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from app.services.citations.resolver import ResolvedCitation, resolve_citations


@dataclass
class VerifiedClaim:
    text: str
    citation_indices: list[int]
    is_supported: bool
    status: str  # "verified" | "partially_supported" | "unsupported_numbers" | "unsupported"
    unsupported_numbers: list[str] = field(default_factory=list)
    cited_citations: list[ResolvedCitation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "citation_indices": self.citation_indices,
            "is_supported": self.is_supported,
            "status": self.status,
            "unsupported_numbers": self.unsupported_numbers,
            "cited_citations": [c.to_dict() for c in self.cited_citations],
        }


@dataclass
class CitationVerificationResult:
    overall_status: str  # "verified" | "partial" | "unsupported"
    verified_claims: list[VerifiedClaim]
    all_citations: list[ResolvedCitation]
    citation_precision: float
    citation_recall: float
    has_numerical_hallucination: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "verified_claims": [c.to_dict() for c in self.verified_claims],
            "all_citations": [c.to_dict() for c in self.all_citations],
            "citation_precision": self.citation_precision,
            "citation_recall": self.citation_recall,
            "has_numerical_hallucination": self.has_numerical_hallucination,
        }


def _extract_numbers_and_dates(text: str) -> list[str]:
    """Extract currency ($42.8M), percentages (28%), integers, and dates."""
    # Pattern matching currency, percentages, decimals, year dates, comma-separated numbers
    pattern = r"\b(?:\$?\d+(?:,\d+)*(?:\.\d+)?%?(?:M|B|K)?|\d{1,2}/\d{1,2}/\d{2,4}|(?:Q[1-4]\s*20\d\d))\b"
    matches = re.findall(pattern, text, re.IGNORECASE)
    cleaned = []
    for m in matches:
        s = m.strip()
        if s and s.isalnum() or any(c in s for c in ("$", "%", ".", "/")):
            cleaned.append(s)
    return cleaned


def verify_claims_against_citations(
    claims: list[Any],
    retrieved_sources: list[dict[str, Any]],
) -> CitationVerificationResult:
    """Verify each claim against its cited sources, checking numerical support."""
    verified_claims: list[VerifiedClaim] = []
    has_numerical_hallucination = False

    # Pre-map sources by 1-based citation index
    sources_by_index: dict[int, dict[str, Any]] = {}
    for i, src in enumerate(retrieved_sources, start=1):
        sources_by_index[i] = src

    all_cited_indices: set[int] = set()

    for raw_claim in claims:
        claim_text = raw_claim.text if hasattr(raw_claim, "text") else raw_claim.get("text", "")
        indices = (
            raw_claim.citation_indices
            if hasattr(raw_claim, "citation_indices")
            else raw_claim.get("citation_indices", [])
        )

        all_cited_indices.update(indices)

        # Resolve citations for this claim
        claim_citations = resolve_citations(indices, retrieved_sources)

        if not indices or not claim_citations:
            # Uncited claim
            verified_claims.append(
                VerifiedClaim(
                    text=claim_text,
                    citation_indices=indices,
                    is_supported=False,
                    status="unsupported",
                    unsupported_numbers=[],
                    cited_citations=[],
                )
            )
            continue

        # Combine source texts for this claim
        combined_source_text = " ".join(
            sources_by_index[idx].get("text", "")
            for idx in indices
            if idx in sources_by_index
        )
        combined_source_lower = combined_source_text.lower()

        # Check numbers and dates
        claim_numbers = _extract_numbers_and_dates(claim_text)
        missing_numbers = []
        for num in claim_numbers:
            clean_num = num.replace("$", "").replace("%", "").lower()
            if clean_num not in combined_source_lower:
                missing_numbers.append(num)

        if missing_numbers:
            has_numerical_hallucination = True
            verified_claims.append(
                VerifiedClaim(
                    text=claim_text,
                    citation_indices=indices,
                    is_supported=False,
                    status="unsupported_numbers",
                    unsupported_numbers=missing_numbers,
                    cited_citations=claim_citations,
                )
            )
        else:
            # Check lexical overlap (words >= 4 chars)
            claim_words = [
                w.lower() for w in re.findall(r"\b[a-zA-Z]{4,}\b", claim_text)
            ]
            overlap = (
                sum(1 for w in claim_words if w in combined_source_lower) / len(claim_words)
                if claim_words
                else 1.0
            )

            if overlap >= 0.40:
                verified_claims.append(
                    VerifiedClaim(
                        text=claim_text,
                        citation_indices=indices,
                        is_supported=True,
                        status="verified",
                        unsupported_numbers=[],
                        cited_citations=claim_citations,
                    )
                )
            else:
                verified_claims.append(
                    VerifiedClaim(
                        text=claim_text,
                        citation_indices=indices,
                        is_supported=True,
                        status="partially_supported",
                        unsupported_numbers=[],
                        cited_citations=claim_citations,
                    )
                )

    all_citations = resolve_citations(sorted(list(all_cited_indices)), retrieved_sources)

    # Compute overall verification status
    if not verified_claims:
        overall_status = "unsupported"
    elif all(c.is_supported and c.status == "verified" for c in verified_claims):
        overall_status = "verified"
    elif any(c.is_supported for c in verified_claims):
        overall_status = "partial"
    else:
        overall_status = "unsupported"

    supported_count = sum(1 for c in verified_claims if c.is_supported)
    precision = round(supported_count / len(verified_claims), 4) if verified_claims else 0.0

    return CitationVerificationResult(
        overall_status=overall_status,
        verified_claims=verified_claims,
        all_citations=all_citations,
        citation_precision=precision,
        citation_recall=1.0 if all_citations else 0.0,
        has_numerical_hallucination=has_numerical_hallucination,
    )
