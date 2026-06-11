from __future__ import annotations
import logging
import os
from typing import Tuple

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class Config:
    # -------------------------------------------------------------------------
    # Environment Mode
    # -------------------------------------------------------------------------
    RLS_ENV: str = os.getenv("RLS_ENV", "LOCAL")

    # -------------------------------------------------------------------------
    # Neo4j
    # -------------------------------------------------------------------------
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://neo4j:7687")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "")
    NEO4J_AUTH: Tuple[str, str] = (NEO4J_USER, NEO4J_PASSWORD)

    # -------------------------------------------------------------------------
    # ChromaDB
    # -------------------------------------------------------------------------
    CHROMA_HOST: str = os.getenv("CHROMA_HOST", "chromadb")
    CHROMA_PORT: int = int(os.getenv("CHROMA_PORT", "8000"))

    # -------------------------------------------------------------------------
    # LLM Service (OpenAI-Compatible)
    # -------------------------------------------------------------------------
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL_NAME", "")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "dummy-key")

    # -------------------------------------------------------------------------
    # Spark
    # -------------------------------------------------------------------------
    SPARK_MASTER: str = os.getenv("SPARK_MASTER", "local[*]")

    # -------------------------------------------------------------------------
    # Data Paths
    # -------------------------------------------------------------------------
    RAW_DATA_PATH: str = os.getenv("RAW_DATA_PATH", "/data/raw")
    PROCESSED_DATA_PATH: str = os.getenv("PROCESSED_DATA_PATH", "/data/processed")

    # -------------------------------------------------------------------------
    # Orchestrator
    # -------------------------------------------------------------------------
    MAX_PATCH_LOOPS: int = int(os.getenv("MAX_PATCH_LOOPS", "3"))
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"

    # -------------------------------------------------------------------------
    # Redis Cache
    # -------------------------------------------------------------------------
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://redis:6379/0")
    REDIS_CACHE_TTL: int = int(os.getenv("REDIS_CACHE_TTL", "3600"))

    # -------------------------------------------------------------------------
    # Security / Auth
    # -------------------------------------------------------------------------
    API_KEY_HEADER: str = os.getenv("API_KEY_HEADER", "X-API-Key")
    API_KEYS: set = set(filter(None, os.getenv("API_KEYS", "").split(",")))
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
    PII_SCRUB_ENABLED: bool = os.getenv("PII_SCRUB_ENABLED", "true").lower() == "true"

    # -------------------------------------------------------------------------
    # MLflow
    # -------------------------------------------------------------------------
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")

    # -------------------------------------------------------------------------
    # OpenTelemetry
    # -------------------------------------------------------------------------
    OTEL_ENDPOINT: str = os.getenv("OTEL_ENDPOINT", "")

    @classmethod
    def validate(cls) -> None:
        """Call once at startup. Raises ValueError for missing required settings."""
        errors = []
        if not cls.NEO4J_PASSWORD:
            errors.append("NEO4J_PASSWORD not set")
        if not cls.LLM_BASE_URL:
            errors.append("LLM_BASE_URL not set")
        if not cls.LLM_MODEL:
            errors.append("LLM_MODEL_NAME not set")
        if errors:
            raise ValueError(f"Missing required config: {'; '.join(errors)}")

        logger.info(
            "Config loaded: env=%s neo4j=%s chroma=%s:%s llm=%s spark=%s",
            cls.RLS_ENV, cls.NEO4J_URI, cls.CHROMA_HOST, cls.CHROMA_PORT,
            cls.LLM_BASE_URL, cls.SPARK_MASTER,
        )
