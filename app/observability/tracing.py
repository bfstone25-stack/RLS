"""
RLS OpenTelemetry Tracing Setup.

Instruments the three stages of the RLS pipeline with distributed traces:
  - Retrieval: ChromaDB vector search + Neo4j PrimeKG/BioGRID subgraph query
  - LLM: Chain-of-thought generation with [TEMPORAL]/[CAUSAL] tags
  - Symbolic: Vg/Vt/Vl verifier ensemble execution

Traces are no-ops when OTEL_ENDPOINT is empty (local dev without Jaeger).
"""
from __future__ import annotations

import logging
from typing import Optional

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.config import Config

logger = logging.getLogger(__name__)

_tracer: Optional[trace.Tracer] = None
_provider: Optional[TracerProvider] = None


def setup_tracing() -> trace.Tracer:
    """
    Initialize OTEL tracing for the RLS service.

    If OTEL_ENDPOINT is configured, exports to Jaeger/OTLP collector.
    Otherwise, uses InMemorySpanExporter (visible in logs at DEBUG level).
    """
    global _tracer, _provider

    resource = Resource.create({
        "service.name": "rls-medical-qa",
        "service.version": "1.0.0",
        "deployment.environment": Config.RLS_ENV,
    })

    provider = TracerProvider(resource=resource)

    if Config.OTEL_ENDPOINT:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            exporter = OTLPSpanExporter(endpoint=Config.OTEL_ENDPOINT, insecure=True)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info("Tracing: OTLP exporter → %s", Config.OTEL_ENDPOINT)
        except ImportError:
            logger.warning("Tracing: OTLP exporter not installed — tracing disabled")
    else:
        # In-memory for local dev / CI — no external dependency
        _memory_exporter = InMemorySpanExporter()
        provider.add_span_processor(
            BatchSpanProcessor(_memory_exporter)
        )
        logger.info("Tracing: in-memory exporter (local dev mode, set OTEL_ENDPOINT for Jaeger)")

    trace.set_tracer_provider(provider)
    _provider = provider
    _tracer = provider.get_tracer("rls.medical_qa")
    return _tracer


def get_tracer() -> trace.Tracer:
    """Return the initialized tracer, or a no-op tracer if setup_tracing() not called."""
    if _tracer is not None:
        return _tracer
    return TracerProvider().get_tracer("rls.medical_qa")
