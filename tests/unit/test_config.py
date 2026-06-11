"""Tests for RLS Config — validates that class-body no longer raises on import."""
from __future__ import annotations
import os
import pytest


def test_config_imports_without_raising():
    """Config must be importable even when optional env vars are missing."""
    from app.config import Config
    assert Config.RLS_ENV in ("LOCAL", "PROD", "TEST")


def test_validate_raises_if_neo4j_password_missing(monkeypatch):
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    import importlib, app.config
    importlib.reload(app.config)
    from app.config import Config
    Config.NEO4J_PASSWORD = ""
    with pytest.raises(ValueError, match="NEO4J_PASSWORD"):
        Config.validate()


def test_validate_raises_if_llm_base_url_missing(monkeypatch):
    from app.config import Config
    original = Config.LLM_BASE_URL
    Config.LLM_BASE_URL = ""
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        Config.validate()
    Config.LLM_BASE_URL = original


def test_new_settings_have_defaults():
    from app.config import Config
    assert Config.REDIS_URL.startswith("redis://")
    assert Config.REDIS_CACHE_TTL > 0
    assert Config.RATE_LIMIT_PER_MINUTE > 0
    assert isinstance(Config.PII_SCRUB_ENABLED, bool)
    assert Config.MLFLOW_TRACKING_URI.startswith("http")


def test_api_keys_parsed_from_env(monkeypatch):
    monkeypatch.setenv("API_KEYS", "key1,key2,key3")
    import importlib, app.config
    importlib.reload(app.config)
    from app.config import Config
    assert "key1" in Config.API_KEYS
    assert "key2" in Config.API_KEYS
    assert len(Config.API_KEYS) >= 2
