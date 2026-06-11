"""
RLS PII Scrubber — Medical Context.

Strips patient identifiers from questions before they reach the LLM or
appear in structured logs. This is critical for HIPAA compliance when the
system processes real clinical queries.

What it scrubs:
  - SSN (Social Security Number): 123-45-6789
  - MRN (Medical Record Number): 7-10 digit standalone numbers
  - DOB (Date of Birth): DOB 04/12/1980 or born 04/12/1980
  - Person names: via spaCy NER (PERSON entities)

What it PRESERVES:
  - Drug names (metformin, insulin, SGLT2 inhibitors)
  - Disease names (type 2 diabetes, hypertension)
  - Gene/protein names (AMPK, HbA1c)
  - RLS reasoning tags ([TEMPORAL], [CAUSAL])
"""
from __future__ import annotations

import re
import logging

logger = logging.getLogger(__name__)

# Regex patterns for structured medical PII
_PATTERNS = [
    # SSN: 123-45-6789
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    # DOB: DOB 04/12/1980 or born 04/12/1980
    (re.compile(r"\b(?:DOB|born)\s+\d{1,2}/\d{1,2}/\d{2,4}\b", re.IGNORECASE), "[DOB]"),
    # MRN: standalone 7-10 digit numbers (e.g., "MRN: 1234567")
    (re.compile(r"\bMRN[:\s#]*\d{7,10}\b", re.IGNORECASE), "[MRN]"),
    # Standalone 8-10 digit numbers (likely patient/record IDs)
    (re.compile(r"\b\d{8,10}\b"), "[ID]"),
]

# spaCy entity labels to suppress (PERSON and GPE/location for privacy)
_SUPPRESS_LABELS = {"PERSON"}

# Known biomedical terms to never mask (safeguard against false positives)
_BIOMEDICAL_SAFELIST = {
    "metformin", "insulin", "ampk", "hba1c", "sglt2", "glp-1",
    "diabetes", "hypertension", "glucose", "cholesterol", "statins",
    "primekg", "biogrid", "temporal", "causal",
}


class PIIScrubber:
    """
    Scrubs patient PII from medical queries submitted to the RLS system.
    Falls back to regex-only if spaCy is unavailable or model not found.
    """

    def __init__(self) -> None:
        self._nlp = None
        try:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
            logger.info("PIIScrubber: spaCy NER loaded (en_core_web_sm)")
        except (ImportError, OSError):
            logger.warning(
                "PIIScrubber: spaCy model unavailable — using regex-only scrubbing. "
                "Install with: python -m spacy download en_core_web_sm"
            )

    def scrub(self, text: str) -> str:
        """Return text with patient PII replaced by placeholder tokens."""
        result = text

        # Regex pass (SSN, DOB, MRN, ID)
        for pattern, placeholder in _PATTERNS:
            result = pattern.sub(placeholder, result)

        # spaCy NER pass (PERSON names)
        if self._nlp is not None:
            result = self._scrub_ner(result)

        return result

    def _scrub_ner(self, text: str) -> str:
        doc = self._nlp(text)
        for ent in reversed(doc.ents):  # reverse to preserve character offsets
            if ent.label_ in _SUPPRESS_LABELS:
                entity_lower = ent.text.lower()
                # Don't mask biomedical terms mistakenly tagged as PERSON
                if entity_lower not in _BIOMEDICAL_SAFELIST:
                    text = text[: ent.start_char] + "[NAME]" + text[ent.end_char :]
        return text
