"""Tests for RLS API key authentication and rate limiting."""
from __future__ import annotations

import os
import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient


def _make_keyed_client(mock_db, mock_llm, api_keys: str):
    """Build a TestClient with API_KEYS enforcement active."""
    from app.config import Config
    from app.main import app
    from tests.conftest import _make_mock_orchestrator

    # Patch Config.API_KEYS directly — avoids env reload complexity
    original = Config.API_KEYS
    Config.API_KEYS = set(filter(None, api_keys.split(",")))

    app.state.orch = _make_mock_orchestrator(mock_db, mock_llm)

    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c
    finally:
        Config.API_KEYS = original


@pytest.fixture
def client_with_keys(mock_db, mock_llm):
    yield from _make_keyed_client(mock_db, mock_llm, "valid-key-xyz")


class TestAPIKeyAuth:
    def test_no_key_returns_401(self, client_with_keys):
        resp = client_with_keys.post("/v1/answer", json={"question": "What is metformin?"})
        assert resp.status_code == 401

    def test_invalid_key_returns_401(self, client_with_keys):
        resp = client_with_keys.post(
            "/v1/answer",
            json={"question": "What is metformin?"},
            headers={"X-API-Key": "wrong-key"},
        )
        assert resp.status_code == 401

    def test_valid_key_returns_200(self, client_with_keys):
        resp = client_with_keys.post(
            "/v1/answer",
            json={"question": "What is metformin?"},
            headers={"X-API-Key": "valid-key-xyz"},
        )
        assert resp.status_code == 200

    def test_healthz_no_auth_required(self, client_with_keys):
        resp = client_with_keys.get("/healthz")
        assert resp.status_code in (200, 503)  # 503 ok — Neo4j is mocked


class TestDevBypass:
    def test_empty_api_keys_allows_all_requests(self, client):
        """When API_KEYS is empty (local dev), all requests are allowed."""
        resp = client.post("/v1/answer", json={"question": "What is insulin?"})
        assert resp.status_code == 200
