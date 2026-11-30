"""Structured JSON logging with request ID correlation and sensitive data redaction."""
from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
from typing import Any

# Context variable for request ID tracking across async calls
request_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id_ctx", default=None
)

SENSITIVE_KEYS = {
    "password",
    "hashed_password",
    "token",
    "access_token",
    "refresh_token",
    "authorization",
    "secret",
    "api_key",
    "gemini_api_key",
    "doc_text",
    "content",
    "extracted_text",
}


def redact_sensitive_data(data: Any) -> Any:
    """Recursively scrub sensitive fields and raw document contents."""
    if isinstance(data, dict):
        scrubbed = {}
        for k, v in data.items():
            if any(s in k.lower() for s in SENSITIVE_KEYS):
                scrubbed[k] = "[REDACTED]"
            else:
                scrubbed[k] = redact_sensitive_data(v)
        return scrubbed
    elif isinstance(data, list):
        return [redact_sensitive_data(item) for item in data]
    return data


class StructuredJsonFormatter(logging.Formatter):
    """Format logs as single-line structured JSON with request correlation."""

    def format(self, record: logging.LogRecord) -> str:
        req_id = request_id_ctx.get()

        log_obj: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        if req_id:
            log_obj["request_id"] = req_id

        # Include custom extra attributes if present
        if hasattr(record, "duration_ms"):
            log_obj["duration_ms"] = record.duration_ms
        if hasattr(record, "status_code"):
            log_obj["status_code"] = record.status_code
        if hasattr(record, "method"):
            log_obj["method"] = record.method
        if hasattr(record, "path"):
            log_obj["path"] = record.path

        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)

        return json.dumps(redact_sensitive_data(log_obj))


def setup_structured_logging(level: int = logging.INFO) -> None:
    """Configure root logger with structured JSON formatting."""
    root = logging.getLogger()
    root.setLevel(level)

    # Avoid duplicate handlers
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StructuredJsonFormatter())
    root.addHandler(handler)
