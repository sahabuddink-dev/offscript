"""Query normalizer and entity/number mismatch protection for semantic cache."""
from __future__ import annotations

import re


def normalize_query(query: str) -> str:
    """Normalize query text for exact hashing and canonical comparison."""
    if not query:
        return ""
    # Lowercase
    normalized = query.lower().strip()
    # Replace multiple whitespaces/tabs/newlines with a single space
    normalized = re.sub(r"\s+", " ", normalized)
    # Remove surrounding/trailing punctuation
    normalized = re.sub(r"[?!.,;]+$", "", normalized).strip()
    return normalized


def extract_entities_and_numbers(text: str) -> dict[str, set[str]]:
    """Extract years, numbers, percentages, quarters, and specific entity tokens."""
    # Years: 19xx or 20xx
    years = set(re.findall(r"\b(19\d\d|20\d\d)\b", text))

    # Quarters: Q1, Q2, Q3, Q4
    quarters = set(m.upper() for m in re.findall(r"\b(q[1-4])\b", text, re.IGNORECASE))

    # All numbers (currency, percentages, standalone integers, decimals, tiers)
    num_matches = re.findall(
        r"\b(?:\$?\d+(?:,\d+)*(?:\.\d+)?%?(?:m|b|k)?|\d+)\b",
        text,
        re.IGNORECASE,
    )
    # Exclude years from general numbers
    numbers = set(m.lower().replace("$", "").replace("%", "") for m in num_matches if m not in years)

    # Named entities, acronyms, departments, locations, and roles
    entity_patterns = [
        r"\b(ceo|cto|cfo|coo|vp|director|intern|senior fellow|admin|contractor|engineer|sales)\b",
        r"\b(aws|gcp|azure|soc2|iso|gdpr|hipaa|pci)\b",
        r"\b(europe|asia|us|uk|california|new york|canadian|australian|us-east-1|eu-west-1)\b",
        r"\b(marketing|r&d|research and development|smb|enterprise|fintech|healthcare)\b",
        r"\b(net\s+profit|gross\s+profit|net\s+margin|gross\s+margin|operating\s+margin|baggage|hotel)\b",
    ]
    entities: set[str] = set()
    for pat in entity_patterns:
        for match in re.findall(pat, text, re.IGNORECASE):
            entities.add(match.lower())

    return {
        "years": years,
        "quarters": quarters,
        "numbers": numbers,
        "entities": entities,
    }


def queries_have_entity_number_mismatch(query_a: str, query_b: str) -> bool:
    """Check if two queries contain conflicting years, numbers, quarters, or entities.

    Returns True if a conflict exists (indicating unsafe near-miss semantic match).
    """
    feats_a = extract_entities_and_numbers(query_a)
    feats_b = extract_entities_and_numbers(query_b)

    # 1. Year mismatch: if both specify a year, they must match
    if feats_a["years"] and feats_b["years"]:
        if feats_a["years"] != feats_b["years"]:
            return True
    elif (feats_a["years"] and not feats_b["years"]) or (not feats_a["years"] and feats_b["years"]):
        # One query is year-specific and the other is general
        return True

    # 2. Quarter mismatch: if both specify a quarter, they must match
    if feats_a["quarters"] and feats_b["quarters"]:
        if feats_a["quarters"] != feats_b["quarters"]:
            return True
    elif (feats_a["quarters"] and not feats_b["quarters"]) or (not feats_a["quarters"] and feats_b["quarters"]):
        return True

    # 3. Explicit number mismatch
    if feats_a["numbers"] and feats_b["numbers"]:
        if feats_a["numbers"] != feats_b["numbers"]:
            return True
    elif feats_a["numbers"] or feats_b["numbers"]:
        # Only one has specific numerical figures
        return True

    # 4. Entity mismatch
    if feats_a["entities"] and feats_b["entities"]:
        if feats_a["entities"] != feats_b["entities"]:
            return True

    return False
