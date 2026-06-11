"""
RLS Prometheus Metrics.

Tracks the key operational signals of the RLS medical QA pipeline:
- How many clinical questions are answered per minute?
- How long does the full Retrieval-LLM-Symbolic loop take?
- How many symbolic patch loops are needed before an answer validates?
- How often does the KG cache serve repeat medical queries?
- Which verifier (Vg/Vt/Vl) is triggering the most patch loops?
"""
from __future__ import annotations

from prometheus_client import Counter, Histogram, Gauge

# Total requests to /v1/answer, labelled by HTTP status
RLS_REQUESTS_TOTAL = Counter(
    "rls_requests_total",
    "Total clinical QA requests processed by the RLS API",
    ["endpoint", "status"],
)

# End-to-end latency of the full Retrieval-LLM-Symbolic pipeline
RLS_PIPELINE_LATENCY = Histogram(
    "rls_pipeline_duration_seconds",
    "End-to-end latency of the RLS reasoning pipeline (retrieval + LLM + symbolic)",
    ["endpoint"],
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0],
)

# Number of symbolic patch loops per request (0 = answer valid on first try)
RLS_PATCH_LOOPS = Histogram(
    "rls_symbolic_patch_loops_total",
    "Number of LLM correction loops triggered by symbolic verification per request",
    buckets=[0, 1, 2, 3],
)

# KG-based cache (Redis): hits = repeat medical queries served from cache
RLS_CACHE_HITS = Counter(
    "rls_cache_hits_total",
    "Medical QA answers served from Redis cache without LLM inference",
)

RLS_CACHE_MISSES = Counter(
    "rls_cache_misses_total",
    "Medical QA requests that required full RLS pipeline inference",
)

# Errors per verifier (Vg=graph, Vt=temporal, Vl=logical)
RLS_VERIFIER_ERRORS = Counter(
    "rls_verifier_errors_total",
    "Verification failures per verifier type (Vg: graph grounding, Vt: temporal, Vl: logical)",
    ["verifier"],
)

# LLM token usage for cost tracking
RLS_LLM_TOKENS = Counter(
    "rls_llm_tokens_total",
    "LLM tokens consumed by the RLS clinical reasoning assistant",
    ["direction"],  # "input" or "output"
)

# Number of active Neo4j graph queries
RLS_NEO4J_QUERIES_ACTIVE = Gauge(
    "rls_neo4j_queries_active",
    "Currently executing PrimeKG/BioGRID subgraph queries",
)
