"""
Tests for RLS SymbolicLayer.

The symbolic layer validates clinical LLM output against PrimeKG/BioGRID
subgraph data. These tests cover the core medical reasoning invariants.
"""
from __future__ import annotations
import pytest
from tests.conftest import SAMPLE_SUBGRAPH_WITH_RELS, SAMPLE_SUBGRAPH_EMPTY


@pytest.fixture
def layer(mock_db, mock_llm):
    from app.symbolic_layer import SymbolicLayer
    return SymbolicLayer(db=mock_db, llm=mock_llm)


class TestSymbolicLayerBaseline:
    """Original tag-checking behavior must still work after ensemble upgrade."""

    def test_valid_output_passes(self, layer):
        text = "[TEMPORAL] Metformin approved in 1990s. [CAUSAL] Activates AMPK pathway."
        result = layer.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["is_valid"] is True
        assert result["errors"] == [] or isinstance(result["errors"], list)

    def test_missing_tags_fails(self, layer):
        text = "Metformin is used for diabetes."
        result = layer.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert result["is_valid"] is False
        assert any("tag" in e.lower() or "temporal" in e.lower() for e in result["errors"])

    def test_causal_claim_with_empty_subgraph_fails(self, layer):
        text = "[CAUSAL] Metformin causes hypoglycemia."
        result = layer.verify(text, SAMPLE_SUBGRAPH_EMPTY)
        assert result["is_valid"] is False

    def test_result_schema(self, layer):
        text = "[TEMPORAL] test [CAUSAL] test"
        result = layer.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert "is_valid" in result
        assert "errors" in result
        assert "patch_instruction" in result

    def test_ensemble_confidence_returned(self, layer):
        text = "[TEMPORAL] test [CAUSAL] test"
        result = layer.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert "ensemble_confidence" in result
        assert 0.0 <= result["ensemble_confidence"] <= 1.0

    def test_verifier_results_returned(self, layer):
        text = "[TEMPORAL] test [CAUSAL] test"
        result = layer.verify(text, SAMPLE_SUBGRAPH_WITH_RELS)
        assert "verifier_results" in result
        assert isinstance(result["verifier_results"], list)
        assert len(result["verifier_results"]) == 3
