"""Shared domain-neutral search alias extraction for M4 indexing and M6 queries.

Ensures numbers, Indian comma grouping, scientific notation, currencies,
math symbols, subscripted variables, and fiscal years match identically
across dense embeddings (embed_text) and PostgreSQL hybrid tsvector (simple + english).
"""
from __future__ import annotations

import re

_COMMA_NUM_RE = re.compile(r"\b(\d{1,3}(?:,\d{2,3})+)\b")
_SCI_CARET_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[x×*]\s*10\^(\d+)\b", re.IGNORECASE)
_SCI_BASE_RE = re.compile(r"\b10\^(\d+)\b")
_SCI_E_RE = re.compile(r"\b(\d+(?:\.\d+)?)e(\d{2,})\b", re.IGNORECASE)
_PCT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*%")
_SUBSCRIPT_VAR_RE = re.compile(r"\b([A-Za-z]{1,2})_([A-Za-z0-9]{1,5})\b")
_FY_LONG_RE = re.compile(r"\bFY\s*-?\s*20(\d{2})\b", re.IGNORECASE)
_FY_SHORT_RE = re.compile(r"\bFY\s*-?\s*(\d{2})\b", re.IGNORECASE)
_YEAR_RANGE_RE = re.compile(r"\b(20\d{2})-(\d{2})\b")

_MONTH_ABBREV = {
    "january": "Jan", "jan": "January",
    "february": "Feb", "feb": "February",
    "march": "Mar", "mar": "March",
    "april": "Apr", "apr": "April",
    "june": "Jun", "jun": "June",
    "july": "Jul", "jul": "July",
    "august": "Aug", "aug": "August",
    "september": "Sep", "sep": "September",
    "october": "Oct", "oct": "October",
    "november": "Nov", "nov": "November",
    "december": "Dec", "dec": "December",
}
_MONTH_TOKEN_RE = re.compile(
    r"\b(" + "|".join(_MONTH_ABBREV.keys()) + r")[-\s]+(\d{4})\b",
    re.IGNORECASE,
)


def expand_search_aliases(text: str, *, max_aliases: int = 24) -> list[str]:
    """Return unique normalized alias tokens extracted from `text`."""
    if not text or not text.strip():
        return []

    lower_src = text.lower()
    aliases: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip()
        if not t:
            return
        tl = t.lower()
        if tl in seen or tl in lower_src:
            return
        seen.add(tl)
        aliases.append(t)

    # 1. Indian & international comma-grouped numbers (3,17,240 -> 317240)
    for m in _COMMA_NUM_RE.finditer(text):
        plain = m.group(1).replace(",", "")
        if len(plain) >= 4:
            _add(plain)

    # 2. Scientific notation (3.3 x 10^18 <-> 3.3e18, 1e18)
    for m in _SCI_CARET_RE.finditer(text):
        coeff, exp = m.group(1), m.group(2)
        _add(f"{coeff}e{exp}")
        _add(f"10^{exp}")
    for m in _SCI_BASE_RE.finditer(text):
        _add(f"1e{m.group(1)}")
    for m in _SCI_E_RE.finditer(text):
        coeff, exp = m.group(1), m.group(2)
        _add(f"{coeff} x 10^{exp}")
        _add(f"10^{exp}")

    # 3. Currency and Indian numeric scale units
    if "₹" in text or re.search(r"\b(?:rs\.?|inr|rupees?)\b", text, re.IGNORECASE):
        _add("INR")
        _add("rupee")
    if re.search(r"\b(?:cr|crores?)\b", text, re.IGNORECASE):
        _add("crore")
        _add("cr")
    if re.search(r"\blakhs?\b", text, re.IGNORECASE):
        _add("lakh")
    if _PCT_RE.search(text) or "percent" in lower_src:
        _add("percent")

    # 4. Math sqrt & subscripted variable names (d_k -> dk)
    if "√" in text or "sqrt" in lower_src:
        _add("sqrt")
    for m in _SUBSCRIPT_VAR_RE.finditer(text):
        _add(f"{m.group(1)}{m.group(2)}")

    # 5. Fiscal years (FY2024 <-> FY24 <-> 2023-24)
    for m in _FY_LONG_RE.finditer(text):
        yy = int(m.group(1))
        _add(f"FY20{yy:02d}")
        _add(f"FY{yy:02d}")
        _add(f"{2000 + yy - 1}-{yy:02d}")
    for m in _FY_SHORT_RE.finditer(text):
        yy = int(m.group(1))
        _add(f"FY20{yy:02d}")
        _add(f"{2000 + yy - 1}-{yy:02d}")
    for m in _YEAR_RANGE_RE.finditer(text):
        y1 = int(m.group(1))
        y2 = int(m.group(2))
        if y2 == (y1 + 1) % 100:
            _add(f"FY{y1 + 1}")
            _add(f"FY{y2:02d}")

    # 6. Month-Year variants (Mar-2024 <-> March 2024)
    for m in _MONTH_TOKEN_RE.finditer(text):
        mon_alt = _MONTH_ABBREV.get(m.group(1).lower())
        if mon_alt:
            _add(f"{mon_alt} {m.group(2)}")

    return aliases[:max_aliases]


def build_aliased_text(text: str, *, extra_aliases: list[str] | None = None) -> str:
    """Append search aliases for indexing (`tsv` and dense `embed_text`)."""
    aliases = expand_search_aliases(text)
    if extra_aliases:
        seen = {a.lower() for a in aliases}
        for ex in extra_aliases:
            t = (ex or "").strip()
            if t and t.lower() not in seen and t.lower() not in text.lower():
                seen.add(t.lower())
                aliases.append(t)
    if not aliases:
        return text
    return f"{text.rstrip()}\n[Aliases: {' '.join(aliases)}]"


def normalize_query_with_aliases(query: str) -> str:
    """Append non-intrusive alias tokens to a search query while keeping original words intact."""
    aliases = expand_search_aliases(query, max_aliases=10)
    if not aliases:
        return query.strip()
    return f"{query.strip()} {' '.join(aliases)}"
