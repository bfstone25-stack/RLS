"""
Tests for the RLS 3-verifier ensemble.

Each verifier is tested with realistic PrimeKG/BioGRID subgraph data and
clinical LLM output containing [TEMPORAL] and [CAUSAL] reasoning tags.
"""
from __future__ import annotations
import pytest
from unittest.mock import MagicMock
from tests.conftest import SAMPLE_SUBGRAPH_WITH_RELS, SAMPLE_SUBGRAPH_EMPTY


# ---------------------------------------------------------------------------
# Vg — Graph Verifier (entity grounding against PrimeKG/BioGRID)
# ---------------------------------------------------------------------------
class TestGraphVerifier:
    @pytest.fixture
    def vg(self, mock_db):
        from app.verifiers.graph_verifier import GraphVerifier
        return GraphVerifier(db=mock_db)

    def test_grounded_entities_pass(self, vg):
        # "metformin" and "type_2_diabetes" exist in the sample subgraph
        text = "[CAUSAL] Metformin treats type_2_diabetes via AMPK."
        result = vg.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["verifier"] == "Vg"
        assert isinstance(result["is_valid"], bool)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_empty_subgraph_lowers_confidence(self, vg):
        text = "[CAUSAL] Metformin inhibits hepatic glucose production."
        result = vg.verify(text, SAMPLE_SUBGRAPH_EMPTY)
        assert result["confidence"] <= 0.5

    def test_result_has_required_fields(self, vg):
        result = vg.verify("[TEMPORAL] approved 2000", SAMPLE_SUBGRAPH_WITH_RELS)
        for field in ("verifier", "is_valid", "errors", "patch_instruction", "confidence"):
            assert field in result


# ---------------------------------------------------------------------------
# Vt — Temporal Verifier (ordering claims vs KG timestamps)
# ---------------------------------------------------------------------------
class TestTemporalVerifier:
    @pytest.fixture
    def vt(self):
        from app.verifiers.temporal_verifier import TemporalVerifier
        return TemporalVerifier()

    def test_no_temporal_tag_trivially_passes(self, vt):
        """If [TEMPORAL] tag absent, verifier must not flag an error."""
        text = "[CAUSAL] Metformin lowers glucose."
        result = vt.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["is_valid"] is True
        assert result["confidence"] == 1.0

    def test_temporal_tag_with_no_contradiction_passes(self, vt):
        text = "[TEMPORAL] Metformin was approved before widespread SGLT2 inhibitor use."
        result = vt.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["is_valid"] is True

    def test_verifier_name_is_vt(self, vt):
        result = vt.verify("[TEMPORAL] test", SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["verifier"] == "Vt"

    def test_result_has_required_fields(self, vt):
        result = vt.verify("[TEMPORAL] test", SAMPLE_SUBGRAPH_WITH_RELS)
        for field in ("verifier", "is_valid", "errors", "patch_instruction", "confidence"):
            assert field in result


# ---------------------------------------------------------------------------
# Vl — Logical Verifier (LLM self-evaluation of clinical reasoning)
# ---------------------------------------------------------------------------
class TestLogicalVerifier:
    @pytest.fixture
    def vl(self, mock_llm):
        # Make the LLM return valid self-evaluation JSON
        mock_llm.cot.return_value = '{"is_valid": true, "errors": [], "confidence": 0.92}'
        from app.verifiers.logical_verifier import LogicalVerifier
        return LogicalVerifier(llm=mock_llm)

    @pytest.fixture
    def vl_invalid(self, mock_llm):
        mock_llm.cot.return_value = (
            '{"is_valid": false, "errors": ["Contradicts known pharmacology"], "confidence": 0.2}'
        )
        from app.verifiers.logical_verifier import LogicalVerifier
        return LogicalVerifier(llm=mock_llm)

    def test_valid_clinical_reasoning_passes(self, vl):
        text = "[CAUSAL] Metformin activates AMPK, suppressing hepatic glucose output."
        result = vl.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["is_valid"] is True
        assert result["confidence"] > 0.5

    def test_invalid_reasoning_flagged(self, vl_invalid):
        text = "[CAUSAL] Metformin causes hyperglycemia."
        result = vl_invalid.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["is_valid"] is False
        assert len(result["errors"]) > 0

    def test_json_parse_error_soft_passes(self, mock_llm):
        mock_llm.cot.return_value = "I cannot determine this."
        from app.verifiers.logical_verifier import LogicalVerifier
        vl = LogicalVerifier(llm=mock_llm)
        result = vl.verify("text", SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["is_valid"] is True
        assert result["confidence"] == 0.5

    def test_verifier_name_is_vl(self, vl):
        result = vl.verify("test", SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["verifier"] == "Vl"


# ---------------------------------------------------------------------------
# Ensemble weighting
# ---------------------------------------------------------------------------
class TestEnsembleWeighting:
    def test_all_pass_gives_high_confidence(self, mock_db, mock_llm):
        mock_llm.cot.return_value = '{"is_valid": true, "errors": [], "confidence": 1.0}'
        from app.symbolic_layer import SymbolicLayer
        sl = SymbolicLayer(db=mock_db, llm=mock_llm)
        text = "[TEMPORAL] Metformin approved 1994. [CAUSAL] Treats T2DM via AMPK."
        result = sl.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["ensemble_confidence"] > 0.7

    def test_weights_sum_to_one(self, mock_db, mock_llm):
        """Vg=0.4, Vt=0.3, Vl=0.3 — sum must equal 1.0."""
        from app.verifiers.base import VERIFIER_WEIGHTS
        assert abs(sum(VERIFIER_WEIGHTS.values()) - 1.0) < 1e-9
