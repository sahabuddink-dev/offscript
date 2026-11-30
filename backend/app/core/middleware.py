"""Request correlation and access logging middleware."""
from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.core.logging import request_id_ctx
from app.core.metrics import MetricsCollector

logger = logging.getLogger("offscript.access")


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Middleware for X-Request-ID injection, duration tracking, and structured access logging."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Resolve or generate X-Request-ID
        req_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        token = request_id_ctx.set(req_id)

        t_start = time.perf_counter()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = req_id
            return response
        except Exception:
            raise
        finally:
            duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            path = request.url.path
            method = request.method

            # Record in metrics
            MetricsCollector.get_instance().record_request(
                method=method,
                path=path,
                status_code=status_code,
                duration_ms=duration_ms,
            )

            # Structured access log
            extra = {
                "method": method,
                "path": path,
                "status_code": status_code,
                "duration_ms": duration_ms,
            }
            logger.info("%s %s -> %d (%0.2fms)", method, path, status_code, duration_ms, extra=extra)
            request_id_ctx.reset(token)
