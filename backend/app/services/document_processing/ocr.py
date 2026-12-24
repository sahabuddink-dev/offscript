"""Tesseract OCR for scanned PDF pages and embedded images."""
from __future__ import annotations

import io
import shutil
import subprocess
from tempfile import NamedTemporaryFile

from app.services.document_processing.base import ProcessingError


def recognize_page(image_bytes: bytes) -> list[dict]:
    """Run Tesseract OCR on image bytes via pytesseract or the tesseract CLI."""
    try:
        import pytesseract
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes))
        text = (pytesseract.image_to_string(img) or "").strip()
        if text:
            return [{"text": text, "confidence": 0.75, "bounding_box": []}]
        return []
    except ImportError:
        pass

    tess_bin = shutil.which("tesseract")
    if not tess_bin:
        raise ProcessingError(
            "This scanned page requires OCR. Install tesseract-ocr to process scanned PDFs."
        )
    with NamedTemporaryFile(prefix="offscript-ocr-", suffix=".png") as image_file:
        image_file.write(image_bytes)
        image_file.flush()
        proc = subprocess.run(
            [tess_bin, image_file.name, "stdout", "--psm", "6"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        text = (proc.stdout or "").strip()
        if text:
            return [{"text": text, "confidence": 0.75, "bounding_box": []}]
        return []
