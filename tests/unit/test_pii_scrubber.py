"""
Tests for RLS PII scrubber — medical context.

The scrubber must strip patient identifiers before questions reach the LLM
or appear in logs. Biomedical terms (drug names, disease names) must survive.
"""
from __future__ import annotations
import pytest


@pytest.fixture
def scrubber():
    from app.middleware.pii_scrubber import PIIScrubber
    return PIIScrubber()


class TestMedicalPIIScrubbing:
    def test_ssn_removed(self, scrubber):
        text = "Patient SSN 123-45-6789 has type 2 diabetes."
        result = scrubber.scrub(text)
        assert "123-45-6789" not in result
        assert "[SSN]" in result

    def test_mrn_removed(self, scrubber):
        text = "MRN: 1234567 — patient prescribed metformin."
        result = scrubber.scrub(text)
        assert "1234567" not in result

    def test_dob_removed(self, scrubber):
        text = "DOB 04/12/1980 — started treatment with insulin."
        result = scrubber.scrub(text)
        assert "04/12/1980" not in result

    def test_biomedical_terms_preserved(self, scrubber):
        """Drug and disease names must NOT be scrubbed."""
        text = "[CAUSAL] Metformin treats type 2 diabetes via AMPK activation."
        result = scrubber.scrub(text)
        assert "Metformin" in result or "metformin" in result.lower()
        assert "AMPK" in result

    def test_rls_tags_preserved(self, scrubber):
        """[TEMPORAL] and [CAUSAL] tags must survive scrubbing."""
        text = "[TEMPORAL] Drug approved in 2005. [CAUSAL] Causes glucose reduction."
        result = scrubber.scrub(text)
        assert "[TEMPORAL]" in result
        assert "[CAUSAL]" in result

    def test_clean_medical_question_unchanged(self, scrubber):
        text = "What is the mechanism of action of metformin in type 2 diabetes?"
        result = scrubber.scrub(text)
        assert "metformin" in result.lower()
        assert "type 2 diabetes" in result.lower()
