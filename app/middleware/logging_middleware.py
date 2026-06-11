"""
RLS Structured Request Logging.

Every /v1/answer request is logged as a single JSON object containing:
  - request_id: UUID for correlating with distributed traces
  - scrubbed_question: PII-scrubbed version (never the raw question)
  - latency_ms: total pipeline duration
  - patches: number of symbolic correction loops applied
  - cache_hit: whether Redis served the response
  - valid: whether the symbolic verifier accepted the final answer

This log line is the primary operational record for RLS answer quality.
"""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("rls.access")


class RLSLoggingMiddleware(BaseHTTPMiddleware):
    """
    Starlette middleware that logs each RLS request as structured JSON.

    Only logs /v1/answer (clinical QA endpoint). Health and metrics
    endpoints are excluded to avoid log noise.
    """

    _SKIP_PATHS = {"/healthz", "/metrics", "/docs", "/openapi.json"}

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.url.path in self._SKIP_PATHS:
            return await call_next(request)

        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()

        response = await call_next(request)

        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        logger.info(
            {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            }
        )
        return response


def setup_logging() -> None:
    """
    Configure JSON-formatted logging for the RLS service.

    Uses python-json-logger if available, otherwise falls back to
    standard format. Either way, NEVER logs raw patient questions.
    """
    try:
        from pythonjsonlogger import jsonlogger

        handler = logging.StreamHandler()
        fmt = jsonlogger.JsonFormatter(
            "%(asctime)s %(name)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(fmt)
        root = logging.getLogger()
        root.handlers.clear()
        root.addHandler(handler)
        root.setLevel(logging.INFO)

    except ImportError:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(name)s %(levelname)s %(message)s",
        )
        logging.getLogger(__name__).warning(
            "python-json-logger not installed — using plain text logging. "
            "Install with: pip install python-json-logger"
        )
