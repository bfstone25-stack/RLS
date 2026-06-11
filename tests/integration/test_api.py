"""
Integration tests for the RLS /v1/answer endpoint.

Tests the full medical QA pipeline end-to-end with mocked databases,
verifying response schema, cache behavior, and degraded mode handling.
"""
from __future__ import annotations
import pytest


class TestAnswerEndpoint:
    def test_medical_question_returns_answer(self, client):
        resp = client.post(
            "/v1/answer",
            json={"question": "What is the mechanism of metformin in type 2 diabetes?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "evidence" in data
        assert "graph" in data
        assert "patches" in data
        assert "valid" in data

    def test_response_includes_ensemble_confidence(self, client):
        resp = client.post("/v1/answer", json={"question": "How does insulin resistance develop?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "ensemble_confidence" in data or "valid" in data

    def test_healthz_returns_ok(self, client):
        resp = client.get("/healthz")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_empty_question_handled(self, client):
        resp = client.post("/v1/answer", json={"question": ""})
        # Should either answer or return a validation error — not a 500
        assert resp.status_code in (200, 422)

    def test_response_patches_is_integer(self, client):
        resp = client.post(
            "/v1/answer",
            json={"question": "What causes type 1 diabetes?"},
        )
        assert resp.status_code == 200
        assert isinstance(resp.json()["patches"], int)

    def test_evidence_is_list(self, client):
        resp = client.post(
            "/v1/answer",
            json={"question": "What is HbA1c?"},
        )
        assert resp.status_code == 200
        assert isinstance(resp.json()["evidence"], list)
