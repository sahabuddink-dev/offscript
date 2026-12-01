"""Text cleaning utilities for extracted document elements (Phase 1)."""
from __future__ import annotations

import re
import unicodedata

BULLET_GLYPHS = "●•▪◦○■□➢➤‣⁃"
_STANDALONE_BULLET_LINE_RE = re.compile(rf"^\s*[{re.escape(BULLET_GLYPHS)}]+\s*$")
_LEADING_BULLET_RE = re.compile(rf"^\s*[{re.escape(BULLET_GLYPHS)}]+\s+")
_INLINE_BULLET_CLUSTER_RE = re.compile(rf"(?:^|\s)[{re.escape(BULLET_GLYPHS)}]+(?:\s+[{re.escape(BULLET_GLYPHS)}]+)*(?=\s|$)")

# Line consisting solely of a list number like "1." or "12."
_ORPHAN_NUMBER_LINE_RE = re.compile(r"^\s*\d+\.\s*$")

# Inline sequence of 2+ consecutive numbers with dots and no text between them:
# e.g. "1. 2. 3. 4." or "For 3. 4. 5. 6. 7. example"
_ORPHAN_NUMBER_RUN_RE = re.compile(r"(?<!\w)(\d+\.(?:\s+\d+\.)+)(?=\s|$)")

_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "ft",
        "\ufb06": "st",
        "\u00ad": "",  # soft hyphen
        "\u2217": "*",  # asterisk operator
    }
)


def normalize_span_text(text: str, font_name: str = "") -> str:
    """Normalize PDF span text (custom Rupee font, ligatures, zero-width chars)."""
    if not text:
        return ""
    out = text.translate(_LIGATURE_MAP)
    if "rupee" in (font_name or "").lower():
        out = out.replace("`", "₹")
    return out


# Hyphenation across line break: "infor-\nmation" -> "information"
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")


def _is_sequential_number_run(run_text: str) -> bool:
    """Return True if run_text is a sequential run like '3. 4. 5.'."""
    nums = [int(n) for n in re.findall(r"\d+", run_text)]
    if len(nums) < 2:
        return False
    return all(nums[i + 1] == nums[i] + 1 for i in range(len(nums) - 1))


def strip_orphan_number_runs(text: str) -> str:
    """Remove inline runs of consecutive orphan list numbers like '3. 4. 5. 6. 7.'."""
    def _replace(match: re.Match[str]) -> str:
        run = match.group(1)
        if _is_sequential_number_run(run):
            return ""
        return match.group(0)

    cleaned = _ORPHAN_NUMBER_RUN_RE.sub(_replace, text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def normalize_unicode_and_whitespace(text: str) -> str:
    """Normalize unicode compatibility characters and clean whitespace."""
    if not text:
        return ""
    # Replace zero-width and non-breaking spaces
    cleaned = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    cleaned = unicodedata.normalize("NFKC", cleaned)
    # Collapse horizontal whitespace
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def clean_extracted_text(text: str, *, preserve_line_breaks: bool = False) -> str:
    """Clean extracted text before chunking.

    - Removes standalone bullet glyphs (●, •, ▪, ◦, etc.) and bullet clusters
    - Removes orphan list-number lines ('1.') and sequential orphan runs ('3. 4. 5.')
    - Keeps real numbered lists attached to their items ('1. Definition', '2. Multicast...')
    - Fixes hyphenation across line breaks ('infor-\\nmation' -> 'information')
    - Joins broken prose lines unless preserve_line_breaks=True (for code/diagrams/lists)
    - Normalizes whitespace and unicode
    """
    if not text:
        return ""

    # 1. Unicode, ligature & zero-width cleanup
    raw = text.translate(_LIGATURE_MAP).replace("\r\n", "\n").replace("\r", "\n")
    raw = raw.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    raw = unicodedata.normalize("NFKC", raw)

    # 2. Fix word-break hyphenation before joining lines (only when not code/diagram)
    if not preserve_line_breaks:
        raw = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", raw)

    # 3. Line-by-line filtering of standalone bullets and orphan numbers
    kept_lines: list[str] = []
    for line in raw.split("\n"):
        stripped = line.strip()
        if not stripped:
            if preserve_line_breaks and kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue
        if _STANDALONE_BULLET_LINE_RE.match(stripped):
            continue
        if not preserve_line_breaks and _ORPHAN_NUMBER_LINE_RE.match(stripped):
            continue

        if preserve_line_breaks:
            kept_lines.append(line.rstrip())
        else:
            # Strip leading standalone bullet glyph if any, keep numbered item prefix like "1. Definition"
            line_clean = _LEADING_BULLET_RE.sub("", stripped)
            line_clean = _INLINE_BULLET_CLUSTER_RE.sub(" ", line_clean)
            line_clean = strip_orphan_number_runs(line_clean)
            line_clean = re.sub(r"[ \t]+", " ", line_clean).strip()
            if line_clean:
                kept_lines.append(line_clean)

    if not kept_lines:
        return ""

    if preserve_line_breaks:
        # Trim leading/trailing blank lines
        while kept_lines and kept_lines[0] == "":
            kept_lines.pop(0)
        while kept_lines and kept_lines[-1] == "":
            kept_lines.pop()
        return "\n".join(kept_lines)

    # Join broken prose lines into a clean single paragraph string
    joined = " ".join(kept_lines)
    joined = strip_orphan_number_runs(joined)
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined
