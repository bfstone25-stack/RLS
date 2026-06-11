"""
Vg — Graph Verifier for RLS.

Checks that the clinical entities mentioned in the LLM's answer are
grounded in the PrimeKG / BioGRID subgraph returned from Neo4j.

PrimeKG contains: diseases, drugs, genes, proteins, biological processes.
BioGRID contains: protein-protein interactions (gene symbols as node IDs).

Grounding logic:
  1. Extract biomedical entity candidates from LLM text using spaCy NER
     (ORG, PRODUCT entities) + a regex pass for gene symbols (ALL_CAPS).
  2. Compare against the sources and targets in the subgraph edges.
  3. If >50% of extracted entities are ungrounded → is_valid=False.
  4. confidence = 1.0 - (ungrounded_ratio)

Why 50%: medical answers legitimately cite background knowledge
(e.g., "the UKPDS trial") not in PrimeKG, so we tolerate some ungrounded
references rather than flagging every answer that uses clinical context.
"""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from app.verifiers.base import BaseVerifier, VerifierResult

if TYPE_CHECKING:
    from app.database import DatabaseConnector

logger = logging.getLogger(__name__)

# Gene/protein symbol pattern: 2-10 uppercase letters, optionally followed by digits
# Matches: AMPK, HBA1C, GLP1, SGLT2, TP53, BRCA1
_GENE_SYMBOL = re.compile(r"\b[A-Z]{2,10}\d*\b")

# spaCy entity labels that represent biomedical entities in clinical text
_BIO_LABELS = {"ORG", "PRODUCT", "CHEMICAL", "GPE"}


class GraphVerifier(BaseVerifier):
    """
    Vg: Verifies clinical answer entities against PrimeKG/BioGRID subgraph.
    Weight: 0.4 (most safety-critical for medical QA grounding).
    """

    name = "Vg"

    def __init__(self, db: "DatabaseConnector") -> None:
        self._db = db
        self._nlp = None
        try:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
        except (ImportError, OSError):
            logger.warning("GraphVerifier: spaCy unavailable — using gene-symbol regex only")

    def _extract_candidate_entities(self, text: str) -> set[str]:
        """
        Extract biomedical entity candidates from clinical text.
        Returns lowercase entity strings for case-insensitive comparison.
        """
        candidates: set[str] = set()

        # RLS reasoning tag words (without brackets) must not be treated as entities
        _RLS_TAG_WORDS = {"TEMPORAL", "CAUSAL"}

        # Gene/protein symbols (ALL_CAPS pattern)
        for match in _GENE_SYMBOL.finditer(text):
            token = match.group(0)
            if token not in _RLS_TAG_WORDS and len(token) >= 2:
                candidates.add(token.lower())

        # spaCy NER for drug/disease names
        if self._nlp:
            doc = self._nlp(text)
            for ent in doc.ents:
                if ent.label_ in _BIO_LABELS:
                    candidates.add(ent.text.lower().strip())

        return candidates

    def _build_kg_node_set(self, subgraph: dict) -> set[str]:
        """Build lowercase set of all node IDs present in PrimeKG/BioGRID subgraph."""
        nodes: set[str] = set()
        for rel in subgraph.get("relationships", []):
            if rel.get("source"):
                nodes.add(str(rel["source"]).lower())
            if rel.get("target"):
                nodes.add(str(rel["target"]).lower())
        for entity in subgraph.get("entities", []):
            nodes.add(str(entity).lower())
        return nodes

    def verify(self, text: str, subgraph: dict, question: str = "") -> VerifierResult:
        has_causal = "[CAUSAL]" in text
        rels = subgraph.get("relationships", [])

        # Hard fail: [CAUSAL] claim with no KG relationships is always invalid.
        # Causal claims in a medical answer must be grounded in PrimeKG/BioGRID evidence.
        if has_causal and not rels:
            return VerifierResult(
                verifier=self.name,
                is_valid=False,
                errors=[
                    "Vg: [CAUSAL] claim present but no supporting relationships found "
                    "in the PrimeKG/BioGRID subgraph."
                ],
                patch_instruction=(
                    "Your answer makes a causal claim but no supporting entity relationships "
                    "were found in the knowledge graph. Either remove the [CAUSAL] tag or "
                    "restrict claims to relationships present in the retrieved subgraph."
                ),
                confidence=0.0,
            )

        candidates = self._extract_candidate_entities(text)
        kg_nodes = self._build_kg_node_set(subgraph)

        if not candidates:
            # No extractable entities (spaCy unavailable, no gene symbols) — soft pass.
            # Confidence is lower when subgraph is also empty (less evidence to verify against).
            confidence = 0.4 if not rels else 0.7
            return VerifierResult(
                verifier=self.name,
                is_valid=True,
                errors=[],
                patch_instruction="",
                confidence=confidence,
            )

        ungrounded = [e for e in candidates if e not in kg_nodes]
        ungrounded_ratio = len(ungrounded) / len(candidates)

        errors = []
        if ungrounded_ratio > 0.5:
            sample = ungrounded[:5]
            errors.append(
                f"Vg: {len(ungrounded)}/{len(candidates)} entities not found in "
                f"PrimeKG/BioGRID subgraph: {sample}"
            )

        confidence = max(0.0, 1.0 - ungrounded_ratio)

        return VerifierResult(
            verifier=self.name,
            is_valid=len(errors) == 0,
            errors=errors,
            patch_instruction=(
                "Ground your claims to entities present in the knowledge graph. "
                "Cite only relationships that appear in the retrieved PrimeKG/BioGRID subgraph."
                if errors else ""
            ),
            confidence=confidence,
        )
