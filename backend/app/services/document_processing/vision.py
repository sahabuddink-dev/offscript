import base64
import hashlib
import http.client
import json
import os
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.core.config import get_gemini_model
from app.services.document_processing.base import ProcessingError

_CACHE_DIR = Path(
    os.getenv(
        "OFFSCRIPT_LLM_CACHE_DIR",
        str(Path(__file__).resolve().parents[4] / "reports" / "llm_cache"),
    )
)
_VISION_SEMAPHORE = threading.BoundedSemaphore(int(os.getenv("VISION_MAX_CONCURRENCY", "2")))


def _vision_cache_get(key: str) -> str | None:
    path = _CACHE_DIR / f"vision_{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("description")
    except Exception:
        return None


def _vision_cache_set(key: str, description: str) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _CACHE_DIR / f"vision_{key}.json"
        path.write_text(json.dumps({"description": description}), encoding="utf-8")
    except Exception:
        pass


def vision_enabled() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def describe_image(image_bytes: bytes, mime_type: str) -> str | None:
    if not image_bytes:
        return None
    img_hash = hashlib.sha256(image_bytes).hexdigest()
    cached = _vision_cache_get(img_hash)
    if cached is not None:
        return cached or None

    raw_key = os.getenv("GEMINI_API_KEY")
    api_key = raw_key.strip() if raw_key else None
    if not api_key:
        return None

    model = get_gemini_model()
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "Describe only meaningful information visible in this "
                            "document visual, such as a chart, diagram, or labeled "
                            "figure. Include visible labels and axis/data values accurately; "
                            "be concise and do not infer missing data."
                        )
                    },
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ]
    }
    request = Request(
        (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        ),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with _VISION_SEMAPHORE:
            with urlopen(request, timeout=30) as response:
                result = json.loads(response.read())
    except (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,
        json.JSONDecodeError,
    ) as error:
        raise ProcessingError("Gemini could not describe an embedded visual.") from error

    try:
        desc = result["candidates"][0]["content"]["parts"][0]["text"].strip() or None
        if desc:
            _vision_cache_set(img_hash, desc)
        return desc
    except (KeyError, IndexError, TypeError) as error:
        raise ProcessingError("Gemini returned an invalid visual description.") from error


def should_describe_image(
    width: int,
    height: int,
    described_count: int,
) -> bool:
    if width <= 0 or height <= 0 or described_count >= 10:
        return False
    # Skip tiny icons, logos, thin horizontal/vertical rules
    if min(width, height) < 100 or width * height < 120_000:
        return False
    aspect = max(width, height) / min(width, height)
    if aspect > 5.5:
        return False
    return True


def describe_ascii_diagram(diagram_text: str) -> str | None:
    """Generate a concise one-line description of an ASCII diagram when GEMINI_API_KEY is set."""
    clean = (diagram_text or "").strip()
    if not clean:
        return None
    diag_hash = hashlib.sha256(clean.encode("utf-8")).hexdigest()
    cached = _vision_cache_get(f"ascii_{diag_hash}")
    if cached is not None:
        return cached or None

    raw_key = os.getenv("GEMINI_API_KEY")
    api_key = raw_key.strip() if raw_key else None
    if not api_key:
        return None

    model = get_gemini_model()
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "Summarize the flow and components shown in this ASCII diagram in "
                            "one concise sentence. Only state what is explicitly shown:\n\n"
                            f"{clean[:1500]}"
                        )
                    }
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 120},
    }
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with _VISION_SEMAPHORE:
            with urlopen(request, timeout=15) as response:
                result = json.loads(response.read())
        text = " ".join(result["candidates"][0]["content"]["parts"][0]["text"].strip().split())
        if text:
            _vision_cache_set(f"ascii_{diag_hash}", text)
        return text or None
    except Exception:
        return None
