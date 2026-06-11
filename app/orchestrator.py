"""RLS Orchestrator — Retrieval-LLM-Symbolic Pipeline."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict

from app.cache.redis_client import InferenceCache
from app.config import Config
from app.database import DatabaseConnector
from app.llm_service import LLMService
from app.middleware.pii_scrubber import PIIScrubber
from app.observability import metrics
from app.symbolic_layer import SymbolicLayer

logger = logging.getLogger(__name__)

# Sentinel used when pybreaker is not installed
_NO_BREAKER = object()


def _make_breaker(fail_max: int, reset_timeout: int, name: str):
    """Return a CircuitBreaker, or _NO_BREAKER sentinel if pybreaker is unavailable."""
    try:
        import pybreaker
        return pybreaker.CircuitBreaker(fail_max=fail_max, reset_timeout=reset_timeout, name=name)
    except ImportError:
        logger.warning("pybreaker not installed — %s circuit breaker disabled", name)
        return _NO_BREAKER


class Orchestrator:
    """
    Wires the full RLS pipeline: Vector RAG + Graph RAG + LLM + Symbolic Verification.

    Entry point: answer(question) → dict with answer, evidence, graph, patches, valid.
    """

    def __init__(self) -> None:
        self.db = DatabaseConnector()
        self.llm = LLMService()
        self.sym = SymbolicLayer(db=self.db, llm=self.llm)
        self.cache = InferenceCache()
        self.scrubber = PIIScrubber()
        self._neo4j_breaker = _make_breaker(fail_max=5, reset_timeout=60, name="neo4j")
        self._llm_breaker = _make_breaker(fail_max=3, reset_timeout=120, name="llm")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer(self, question: str) -> Dict[str, Any]:
        start = time.perf_counter()
        safe_q = self.scrubber.scrub(question) if Config.PII_SCRUB_ENABLED else question

        cached = self.cache.get(safe_q)
        if cached:
            metrics.RLS_CACHE_HITS.inc()
            return {**cached, "cache_hit": True}
        metrics.RLS_CACHE_MISSES.inc()

        docs, subgraph = self._retrieve(safe_q)
        evidence = "\n---\n".join(docs)

        draft = self._call_llm(safe_q, evidence)
        if draft is None:
            return self._degraded_response(safe_q, docs, subgraph, start)

        text, valid, confidence, patches = self._symbolic_loop(safe_q, evidence, draft, subgraph)

        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        self._emit_metrics(valid, patches, start)

        result = {
            "question": safe_q,
            "answer": text,
            "evidence": docs,
            "graph": subgraph,
            "patches": patches,
            "valid": valid,
            "ensemble_confidence": confidence,
            "latency_ms": latency_ms,
            "cache_hit": False,
            "degraded": False,
        }
        self.cache.set(safe_q, result)
        return result

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------
    # Private pipeline stages
    # ------------------------------------------------------------------

    def _retrieve(self, question: str):
        """Stage 1: ChromaDB vector search + Neo4j PrimeKG/BioGRID subgraph."""
        try:
            docs = self.db.search_vectors(question, top_k=3)
        except Exception as e:
            logger.error("ChromaDB search failed: %s", e)
            docs = []

        tokens = [t for t in question.replace(",", " ").split() if t.isalnum() and len(t) > 2]
        try:
            subgraph = self._call(self._neo4j_breaker, self.db.query_subgraph, tokens[:5])
        except Exception as e:
            logger.warning("Neo4j subgraph query failed: %s", e)
            subgraph = {"entities": tokens[:5], "relationships": []}

        return docs, subgraph

    def _call_llm(self, question: str, evidence: str, feedback: str | None = None) -> str | None:
        """Stage 2: LLM chain-of-thought call, returns None on breaker-open / hard failure."""
        try:
            return self._call(self._llm_breaker, self.llm.cot, question, evidence, feedback=feedback)
        except Exception as e:
            logger.error("LLM call failed: %s", e)
            return None

    def _symbolic_loop(
        self, question: str, evidence: str, draft: str, subgraph: dict
    ) -> tuple[str, bool, float, int]:
        """
        Stage 3: Symbolic verification loop (S in RLS).

        Runs Vg + Vt + Vl. If any fail, patches the LLM answer using the
        combined patch instruction. Repeats up to MAX_PATCH_LOOPS times.

        Returns: (final_text, is_valid, ensemble_confidence, patch_count)
        """
        text, patches = draft, 0
        valid, confidence = True, 0.0

        while patches < Config.MAX_PATCH_LOOPS:
            report = self.sym.verify(text, subgraph, question=question)
            valid = report["is_valid"]
            confidence = report.get("ensemble_confidence", 0.0)

            for vr in report.get("verifier_results", []):
                if vr["errors"]:
                    metrics.RLS_VERIFIER_ERRORS.labels(verifier=vr["verifier"]).inc(len(vr["errors"]))

            if valid:
                break

            patched = self._call_llm(question, evidence, feedback=report["patch_instruction"])
            if patched is None:
                logger.warning("LLM patch call failed — stopping correction loop")
                break

            text = patched
            patches += 1

        return text, valid, confidence, patches

    def _emit_metrics(self, valid: bool, patches: int, start: float) -> None:
        metrics.RLS_PATCH_LOOPS.observe(patches)
        metrics.RLS_REQUESTS_TOTAL.labels(
            endpoint="/v1/answer", status="valid" if valid else "invalid"
        ).inc()
        metrics.RLS_PIPELINE_LATENCY.labels(endpoint="/v1/answer").observe(
            time.perf_counter() - start
        )

    def _degraded_response(self, question: str, docs: list, subgraph: dict, start: float) -> dict:
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        metrics.RLS_REQUESTS_TOTAL.labels(endpoint="/v1/answer", status="degraded").inc()
        return {
            "question": question,
            "answer": "The clinical reasoning service is temporarily unavailable. Please retry.",
            "evidence": docs,
            "graph": subgraph,
            "patches": 0,
            "valid": False,
            "ensemble_confidence": 0.0,
            "degraded": True,
            "latency_ms": latency_ms,
            "cache_hit": False,
        }

    @staticmethod
    def _call(breaker, fn, *args, **kwargs):
        """Call fn through a circuit breaker, or directly if breaker is the sentinel."""
        if breaker is _NO_BREAKER:
            return fn(*args, **kwargs)
        return breaker.call(fn, *args, **kwargs)
