"""
RLS Inference Cache (Redis).

Caches the full RLS pipeline output for repeat medical questions.

Cache key design:
  SHA-256(f"{LLM_MODEL}:{normalized_question}")

Including the model name means upgrading the clinical LLM
(e.g., Llama-3-8B → Llama-3-70B) automatically invalidates all cached
answers — important for medical accuracy when the model changes.

Only caches answers where symbolic verification passed (valid=True).
Unverified or degraded answers are never cached to avoid serving
clinically incorrect responses to repeat queries.

Graceful degradation: if Redis is unreachable, the full RLS pipeline
runs normally. Cache is advisory, not critical path.
"""
from __future__ import annotations

import hashlib
import json
import logging

import redis

from app.config import Config

logger = logging.getLogger(__name__)


class InferenceCache:
    """Thread-safe Redis wrapper for RLS medical QA inference caching."""

    def __init__(self) -> None:
        try:
            self._redis = redis.from_url(Config.REDIS_URL, decode_responses=True)
            self._redis.ping()
            self._ttl = Config.REDIS_CACHE_TTL
            logger.info("InferenceCache: Redis connected (%s, TTL=%ds)", Config.REDIS_URL, self._ttl)
        except redis.RedisError as e:
            logger.warning("InferenceCache: Redis unavailable (%s) — caching disabled", e)
            self._redis = None
            self._ttl = 0

    @property
    def available(self) -> bool:
        return self._redis is not None

    def _make_key(self, question: str) -> str:
        """
        Stable cache key for a medical question.
        Includes model name so upgrading the clinical LLM invalidates cache.
        """
        normalized = question.strip().lower()
        raw = f"{Config.LLM_MODEL}:{normalized}"
        digest = hashlib.sha256(raw.encode()).hexdigest()
        return f"rls:answer:{digest}"

    def get(self, question: str) -> dict | None:
        """Return cached RLS pipeline output, or None on cache miss / Redis error."""
        if not self.available:
            return None
        try:
            key = self._make_key(question)
            raw = self._redis.get(key)
            if raw is None:
                return None
            logger.debug("InferenceCache: hit key=%s", key[:16])
            return json.loads(raw)
        except (redis.RedisError, json.JSONDecodeError) as e:
            logger.warning("InferenceCache.get error: %s", e)
            return None

    def set(self, question: str, result: dict) -> None:
        """
        Cache an RLS pipeline result.

        Only caches answers that passed symbolic verification (valid=True).
        Answers rejected by Vg/Vt/Vl are never cached.
        """
        if not self.available:
            return
        if not result.get("valid", False):
            logger.debug("InferenceCache: skip caching invalid answer (symbolic verification failed)")
            return
        try:
            key = self._make_key(question)
            self._redis.setex(key, self._ttl, json.dumps(result))
            logger.debug("InferenceCache: stored key=%s ttl=%ds", key[:16], self._ttl)
        except redis.RedisError as e:
            logger.warning("InferenceCache.set error: %s", e)

    def ping(self) -> bool:
        if not self.available:
            return False
        try:
            return self._redis.ping()
        except redis.RedisError:
            return False
