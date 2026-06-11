"""
RLS Verifier Base — Abstract interface for the symbolic verification ensemble.

The three verifiers correspond to the three dimensions of clinical reasoning
quality that the RLS system must guarantee:

  Vg (GraphVerifier)    — Is the answer grounded in PrimeKG/BioGRID entities?
  Vt (TemporalVerifier) — Do temporal claims respect KG timestamps?
  Vl (LogicalVerifier)  — Is the clinical causal chain internally consistent?

Ensemble weights reflect clinical importance:
  Vg=0.4 (graph grounding is most safety-critical for medical QA)
  Vt=0.3 (temporal ordering matters for disease progression / drug approval)
  Vl=0.3 (logical consistency is important but partially covered by Vg)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypedDict


class VerifierResult(TypedDict):
    verifier: str        # "Vg", "Vt", or "Vl"
    is_valid: bool       # Pass/fail for this verifier
    errors: list         # Specific issues found (empty list = clean)
    patch_instruction: str  # Feedback to inject into LLM correction loop
    confidence: float    # 0.0–1.0 confidence in the answer's validity


# Ensemble weights — must sum to 1.0
VERIFIER_WEIGHTS: dict[str, float] = {
    "Vg": 0.4,  # Graph grounding (PrimeKG/BioGRID entity verification)
    "Vt": 0.3,  # Temporal ordering (disease progression, drug approval timelines)
    "Vl": 0.3,  # Logical consistency (causal chain self-evaluation)
}


class BaseVerifier(ABC):
    """Abstract base for all RLS symbolic verifiers."""

    name: str  # Must be "Vg", "Vt", or "Vl"

    @abstractmethod
    def verify(self, text: str, subgraph: dict, question: str = "") -> VerifierResult:
        """
        Verify the LLM's clinical answer against the PrimeKG/BioGRID subgraph.

        Args:
            text:     The LLM's generated clinical answer (contains [TEMPORAL]/[CAUSAL] tags)
            subgraph: PrimeKG/BioGRID edges with source, relation, target, timestamp, confidence
            question: Original medical question (used by Vl for self-evaluation context)

        Returns:
            VerifierResult with is_valid, errors, patch_instruction, and confidence.
        """
        ...
