"""RLS FastAPI Application — Retrieval-LLM-Symbolic Medical QA API."""

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.auth.api_key import require_api_key
from app.config import Config
from app.middleware.logging_middleware import RLSLoggingMiddleware, setup_logging
from app.observability.tracing import setup_tracing
from app.orchestrator import Orchestrator

logger = logging.getLogger(__name__)

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    Config.validate()
    setup_tracing()
    if getattr(app.state, "orch", None) is None:
        app.state.orch = Orchestrator()
    cache_status = "disabled"
    if getattr(app.state.orch, "cache", None) is not None:
        cache_status = "redis" if app.state.orch.cache.available else "disabled"
    logger.info(
        "RLS API started — env=%s llm=%s cache=%s",
        Config.RLS_ENV,
        Config.LLM_MODEL,
        cache_status,
    )
    yield
    app.state.orch.close()
    logger.info("RLS API shutdown complete")


app = FastAPI(
    title="RLS Medical QA API",
    description=(
        "Retrieval-LLM-Symbolic framework for interpretable, time-aware medical question answering. "
        "Combines PrimeKG/BioGRID knowledge graph retrieval with LLM chain-of-thought reasoning "
        "and symbolic verification (Vg + Vt + Vl)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(RLSLoggingMiddleware)
app.mount("/metrics", make_asgi_app())


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class QARequest(BaseModel):
    question: str


class VerifierResult(BaseModel):
    verifier: str
    is_valid: bool
    errors: list[str]
    confidence: float


class QAResponse(BaseModel):
    question: str
    answer: str
    evidence: list[str]
    graph: dict[str, Any]
    patches: int
    valid: bool
    ensemble_confidence: float
    latency_ms: float
    cache_hit: bool
    degraded: bool = False


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/v1/answer", response_model=QAResponse)
@limiter.limit(f"{Config.RATE_LIMIT_PER_MINUTE}/minute")
async def answer(
    req: QARequest,
    request: Request,
    _key: str | None = Security(require_api_key),
):
    """
    Submit a medical question to the RLS pipeline.

    Returns the symbolically-verified clinical answer alongside PrimeKG/BioGRID
    graph evidence, retrieval snippets, patch loop count, and ensemble confidence.
    """
    orch: Orchestrator = request.app.state.orch
    try:
        return orch.answer(req.question)
    except Exception as e:
        logger.error("RLS pipeline error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"RLS pipeline error: {e}")


@app.get("/healthz")
async def healthz(request: Request):
    """
    Liveness + readiness probe.
    Returns 503 with status="degraded" if Neo4j is unreachable.
    """
    orch: Orchestrator | None = getattr(request.app.state, "orch", None)
    if orch is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")

    health: dict[str, Any] = {
        "status": "ok",
        "env": Config.RLS_ENV,
        "llm_model": Config.LLM_MODEL,
        "cache": "redis" if orch.cache.ping() else "disabled",
    }

    try:
        orch.db.driver.verify_connectivity()
        health["neo4j"] = "ok"
    except Exception as e:
        health["neo4j"] = f"error: {e}"
        health["status"] = "degraded"

    return JSONResponse(content=health, status_code=200 if health["status"] == "ok" else 503)
