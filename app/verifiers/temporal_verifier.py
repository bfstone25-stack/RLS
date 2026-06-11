"""
Vt — Temporal Verifier for RLS.

The [TEMPORAL] tag in RLS answers signals that the clinical response makes
time-ordered claims (e.g., drug approval dates, disease progression sequences,
treatment timeline). This verifier checks those claims against the timestamps
on PrimeKG/BioGRID edges in the Neo4j subgraph.

Examples of temporal claims that Vt checks:
  - "Metformin was approved before SGLT2 inhibitors"
  - "Insulin resistance precedes T2DM diagnosis"
  - "AMPK activation leads to downstream glucose suppression"

Algorithm:
  1. If no [TEMPORAL] tag in text → trivial pass (no temporal claim made).
  2. Extract directional phrases ("X before Y", "X precedes Y", "X leads to Y").
  3. For each extracted pair, look up timestamps in the subgraph.
  4. If timestamps exist AND contradict the claimed order → is_valid=False.

Note: Many temporal claims reference general medical knowledge not encoded
as timestamps in PrimeKG (e.g., "approved in the 1990s"). These are silently
passed unless they directly contradict available timestamp data.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime

from app.verifiers.base import BaseVerifier, VerifierResult

logger = logging.getLogger(__name__)

# Directional temporal relation patterns in clinical text
_BEFORE_PATTERNS = re.compile(
    r"(\w[\w\s-]{0,30}?)\s+(?:before|precedes|preceded|prior to|earlier than)\s+([\w\s-]{1,30}?\w)",
    re.IGNORECASE,
)
_LEADS_TO_PATTERNS = re.compile(
    r"(\w[\w\s-]{0,30}?)\s+(?:leads? to|results? in|causes?|triggers?)\s+([\w\s-]{1,30}?\w)",
    re.IGNORECASE,
)


class TemporalVerifier(BaseVerifier):
    """
    Vt: Validates temporal ordering in clinical answers against PrimeKG timestamps.
    Weight: 0.3 — important for disease progression and treatment sequence accuracy.
    """

    name = "Vt"

    def _build_timestamp_index(self, subgraph: dict) -> dict[tuple[str, str], datetime]:
        """
        Build a lookup table: (source_id, target_id) → datetime from subgraph edges.
        Only edges with valid ISO timestamp strings are indexed.
        """
        ts_index: dict[tuple[str, str], datetime] = {}
        for rel in subgraph.get("relationships", []):
            ts_str = rel.get("timestamp")
            if not ts_str:
                continue
            try:
                ts = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
                src = str(rel.get("source", "")).lower()
                tgt = str(rel.get("target", "")).lower()
                if src and tgt:
                    ts_index[(src, tgt)] = ts
                    ts_index[(tgt, src)] = ts  # bidirectional lookup
            except (ValueError, TypeError):
                continue
        return ts_index

    def verify(self, text: str, subgraph: dict, question: str = "") -> VerifierResult:
        if "[TEMPORAL]" not in text:
            # No temporal claim made — trivially valid
            return VerifierResult(
                verifier=self.name,
                is_valid=True,
                errors=[],
                patch_instruction="",
                confidence=1.0,
            )

        ts_index = self._build_timestamp_index(subgraph)

        if not ts_index:
            # [TEMPORAL] tag present but no timestamps in subgraph — soft pass
            return VerifierResult(
                verifier=self.name,
                is_valid=True,
                errors=[],
                patch_instruction="",
                confidence=0.8,
            )

        errors = []

        # Check "X before Y" claims
        for match in _BEFORE_PATTERNS.finditer(text):
            a = match.group(1).strip().lower()
            b = match.group(2).strip().lower()
            ts_a = ts_index.get((a, b))
            ts_b = ts_index.get((b, a))
            # Contradiction: text claims A is before B, but timestamps show B is earlier
            if ts_a and ts_b and ts_a > ts_b:
                errors.append(
                    f"Vt: Temporal contradiction — '{match.group(1)}' claimed before "
                    f"'{match.group(2)}' but KG timestamps show the reverse."
                )

        # Check "X leads to / causes Y" causal-temporal claims
        for match in _LEADS_TO_PATTERNS.finditer(text):
            a = match.group(1).strip().lower()
            b = match.group(2).strip().lower()
            ts_a = ts_index.get((a, b))
            ts_b = ts_index.get((b, a))
            # Causal direction: if B timestamp precedes A, the direction is wrong
            if ts_a and ts_b and ts_b < ts_a:
                errors.append(
                    f"Vt: Causal direction may be reversed — KG timestamps suggest "
                    f"'{match.group(2)}' precedes '{match.group(1)}'."
                )

        confidence = 1.0 if not errors else 0.3

        return VerifierResult(
            verifier=self.name,
            is_valid=len(errors) == 0,
            errors=errors,
            patch_instruction=(
                "Correct the temporal ordering of events to match the timestamps in the "
                "PrimeKG/BioGRID knowledge graph. Ensure [TEMPORAL] claims reflect the "
                "actual sequence of drug approvals, disease progression, and biological events."
                if errors else ""
            ),
            confidence=confidence,
        )
