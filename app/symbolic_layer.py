"""
RLS Symbolic Layer — 3-Verifier Ensemble Coordinator.

Coordinates the three symbolic verifiers that constitute the 'S' in RLS:

  Vg (GraphVerifier)    — Entity grounding against PrimeKG / BioGRID
  Vt (TemporalVerifier) — Temporal ordering vs KG edge timestamps
  Vl (LogicalVerifier)  — Clinical causal consistency via LLM self-evaluation

All three run for every verification call. Results are aggregated using
weighted confidence (Vg=0.4, Vt=0.3, Vl=0.3) — weights reflect the
relative clinical importance of each dimension.

The orchestrator's patch loop uses `is_valid` (boolean AND of all three)
to decide whether to re-invoke the LLM with correction feedback.
`ensemble_confidence` is exposed in the API response for downstream
confidence-threshold filtering by clients.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List

from app.verifiers.base import VERIFIER_WEIGHTS, VerifierResult
from app.verifiers.graph_verifier import GraphVerifier
from app.verifiers.logical_verifier import LogicalVerifier
from app.verifiers.temporal_verifier import TemporalVerifier

if TYPE_CHECKING:
    from app.database import DatabaseConnector
    from app.llm_service import LLMService

logger = logging.getLogger(__name__)


class SymbolicLayer:
    """
    Symbolic verification stage of the RLS pipeline.

    Replaces the original tag-only check with a full 3-verifier ensemble
    grounded in PrimeKG/BioGRID knowledge graph data.
    """

    def __init__(self, db: "DatabaseConnector", llm: "LLMService") -> None:
        self.vg = GraphVerifier(db=db)
        self.vt = TemporalVerifier()
        self.vl = LogicalVerifier(llm=llm)

    def verify(self, text: str, subgraph: Dict[str, Any], question: str = "") -> Dict[str, Any]:
        """
        Run all three verifiers and aggregate results.

        Args:
            text:     LLM clinical answer (contains [TEMPORAL]/[CAUSAL] tags)
            subgraph: PrimeKG/BioGRID edges from Neo4j {entities: [...], relationships: [...]}
            question: Original medical question (passed to Vl for self-evaluation context)

        Returns dict with: is_valid, ensemble_confidence, errors, patch_instruction, verifier_results.
        """
        if "[TEMPORAL]" not in text and "[CAUSAL]" not in text:
            return {
                "is_valid": False,
                "ensemble_confidence": 0.0,
                "errors": [
                    "RLS answers must include [TEMPORAL] or [CAUSAL] tags for symbolic verification."
                ],
                "patch_instruction": (
                    "Include [TEMPORAL] or [CAUSAL] tags to mark temporal or causal reasoning in the clinical answer. "
                    "Tagging is required so the symbolic verifier can verify the answer against the knowledge graph."
                ),
                "verifier_results": [],
            }

        results: List[VerifierResult] = [
            self.vg.verify(text, subgraph, question),
            self.vt.verify(text, subgraph, question),
            self.vl.verify(text, subgraph, question),
        ]

        # Log per-verifier outcome for Prometheus / structured logging
        for r in results:
            if not r["is_valid"]:
                logger.debug(
                    "SymbolicLayer: %s failed — %s", r["verifier"], r["errors"]
                )

        # Weighted ensemble confidence
        ensemble_confidence = sum(
            r["confidence"] * VERIFIER_WEIGHTS.get(r["verifier"], 0.0)
            for r in results
        )

        all_errors: List[str] = [e for r in results for e in r["errors"]]
        patch_instructions = [
            r["patch_instruction"] for r in results if r["patch_instruction"]
        ]

        return {
            "is_valid": all(r["is_valid"] for r in results),
            "ensemble_confidence": round(ensemble_confidence, 4),
            "errors": all_errors,
            "patch_instruction": " | ".join(patch_instructions) if patch_instructions else "",
            "verifier_results": list(results),
        }
