"""
RLS API Key Authentication.

The /v1/answer endpoint handles sensitive medical questions. API key auth
prevents unauthenticated callers from driving LLM costs or accessing
clinical reasoning outputs.

Dev bypass: if API_KEYS is empty (local dev / CI without keys configured),
all requests are allowed. Set at least one key in production.
"""
from __future__ import annotations

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.config import Config

_api_key_header = APIKeyHeader(name=Config.API_KEY_HEADER, auto_error=False)


async def require_api_key(key: str | None = Security(_api_key_header)) -> str | None:
    """
    FastAPI dependency injected into /v1/answer.

    - No keys configured → allow (dev mode)
    - Keys configured + correct key → allow
    - Keys configured + wrong/missing key → 401
    """
    if not Config.API_KEYS:
        return None  # dev bypass
    if key and key in Config.API_KEYS:
        return key
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key. Provide X-API-Key header.",
    )
