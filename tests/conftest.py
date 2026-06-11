"""
Shared fixtures for RLS test suite.

All fixtures use realistic RLS data shapes:
- Subgraphs: PrimeKG/BioGRID edges with medical entities, timestamps, confidence
- LLM output: clinical CoT text with [TEMPORAL] and [CAUSAL] tags
- Redis: fakeredis in-memory store
"""
from __future__ import annotations

import os
import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

# Set required env vars BEFORE importing any app modules.
# API_KEYS is intentionally empty here so the default `client` fixture
# uses dev-bypass mode (no auth check). Use `client_with_keys` for auth tests.
os.environ["NEO4J_PASSWORD"] = "testpassword"
os.environ["LLM_BASE_URL"] = "http://mock-llm/v1"
os.environ["LLM_MODEL_NAME"] = "test-model"
os.environ["REDIS_URL"] = "redis://localhost:6379/15"
os.environ["API_KEYS"] = ""   # dev bypass — auth tests use their own fixture
os.environ["PII_SCRUB_ENABLED"] = "false"  # simpler for most unit tests


# ---------------------------------------------------------------------------
# RLS-specific test data
# ---------------------------------------------------------------------------

SAMPLE_QUESTION = "What is the relationship between metformin and type 2 diabetes?"

# Realistic LLM output from the RLS clinical reasoning assistant
SAMPLE_COT_VALID = (
    "[TEMPORAL] Metformin was first approved for type 2 diabetes in the 1990s. "
    "[CAUSAL] Metformin reduces hepatic glucose production, which lowers fasting blood glucose. "
    "Evidence supports its first-line use based on the UK Prospective Diabetes Study."
)

SAMPLE_COT_NO_TAGS = (
    "Metformin is used for type 2 diabetes. It works by reducing glucose in the liver."
)

# PrimeKG-style subgraph (disease-drug-gene relationships)
SAMPLE_SUBGRAPH_WITH_RELS = {
    "entities": ["metformin", "type_2_diabetes", "AMPK"],
    "relationships": [
        {
            "source": "metformin",
            "relation": "treats",
            "target": "type_2_diabetes",
            "timestamp": "2000-01-01T00:00:00",
            "confidence": 0.95,
        },
        {
            "source": "metformin",
            "relation": "activates",
            "target": "AMPK",
            "timestamp": "2005-06-15T00:00:00",
            "confidence": 0.88,
        },
        {
            "source": "AMPK",
            "relation": "inhibits",
            "target": "hepatic_glucose_production",
            "timestamp": "2005-06-15T00:00:00",
            "confidence": 0.82,
        },
    ],
}

SAMPLE_SUBGRAPH_EMPTY = {
    "entities": ["metformin"],
    "relationships": [],
}

# ChromaDB-style retrieved evidence snippets
SAMPLE_EVIDENCE_DOCS = [
    "Metformin reduces hepatic glucose output via AMPK activation (UKPDS, 1998).",
    "Type 2 diabetes is characterized by insulin resistance and impaired beta-cell function.",
    "First-line pharmacotherapy for T2DM includes metformin absent contraindications (ADA 2023).",
]


# ---------------------------------------------------------------------------
# Mock fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_db():
    """DatabaseConnector mock with PrimeKG/BioGRID-shaped subgraph responses."""
    db = MagicMock()
    db.search_vectors.return_value = SAMPLE_EVIDENCE_DOCS
    db.query_subgraph.return_value = SAMPLE_SUBGRAPH_WITH_RELS
    db.write_edge.return_value = None
    db.close.return_value = None
    return db


@pytest.fixture
def mock_db_empty():
    """DatabaseConnector mock returning empty subgraph (no KG relationships found)."""
    db = MagicMock()
    db.search_vectors.return_value = SAMPLE_EVIDENCE_DOCS
    db.query_subgraph.return_value = SAMPLE_SUBGRAPH_EMPTY
    db.write_edge.return_value = None
    db.close.return_value = None
    return db


@pytest.fixture
def mock_llm():
    """LLMService mock returning valid clinical CoT output."""
    llm = MagicMock()
    llm.cot.return_value = SAMPLE_COT_VALID
    return llm


@pytest.fixture
def mock_llm_no_tags():
    """LLMService mock returning output without required RLS tags."""
    llm = MagicMock()
    llm.cot.return_value = SAMPLE_COT_NO_TAGS
    return llm


@pytest.fixture
def mock_redis():
    """Fakeredis in-memory store for inference cache tests."""
    try:
        import fakeredis
        return fakeredis.FakeRedis(decode_responses=True)
    except ImportError:
        r = MagicMock()
        r.get.return_value = None
        r.setex.return_value = True
        r.ping.return_value = True
        return r


def _make_mock_orchestrator(mock_db, mock_llm):
    """
    Build an Orchestrator-shaped object without touching Neo4j, ChromaDB, or Redis.
    Uses __new__ to skip __init__, then manually wires all required attributes.
    """
    from app.orchestrator import Orchestrator, _NO_BREAKER
    from app.symbolic_layer import SymbolicLayer

    orch = Orchestrator.__new__(Orchestrator)
    orch.db = mock_db
    orch.llm = mock_llm

    # Symbolic layer using the same mocks
    orch.sym = SymbolicLayer.__new__(SymbolicLayer)
    from app.verifiers.graph_verifier import GraphVerifier
    from app.verifiers.temporal_verifier import TemporalVerifier
    from app.verifiers.logical_verifier import LogicalVerifier
    orch.sym.vg = GraphVerifier(db=mock_db)
    orch.sym.vt = TemporalVerifier()
    # Vl returns valid JSON so tests don't fail on LLM self-evaluation
    mock_vl_llm = MagicMock()
    mock_vl_llm.cot.return_value = '{"is_valid": true, "errors": [], "confidence": 0.9}'
    orch.sym.vl = LogicalVerifier(llm=mock_vl_llm)

    # PII scrubber — pass-through (PII_SCRUB_ENABLED=false in test env)
    mock_scrubber = MagicMock()
    mock_scrubber.scrub.side_effect = lambda text: text
    orch.scrubber = mock_scrubber

    # Redis cache — always miss, never stores
    mock_cache = MagicMock()
    mock_cache.get.return_value = None
    mock_cache.set.return_value = None
    mock_cache.available = False
    mock_cache.ping.return_value = False
    orch.cache = mock_cache

    # Circuit breakers disabled (sentinel) — no pybreaker needed
    orch._neo4j_breaker = _NO_BREAKER
    orch._llm_breaker = _NO_BREAKER

    return orch


@pytest.fixture
def client(mock_db, mock_llm):
    """
    FastAPI TestClient with RLS dependencies injected as mocks.
    No auth (API_KEYS empty → dev bypass), no Neo4j/ChromaDB/Redis.
    """
    from app.main import app

    app.state.orch = _make_mock_orchestrator(mock_db, mock_llm)

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
