from __future__ import annotations
import os
from typing import Tuple
from dotenv import load_dotenv

# Load .env eagerly
load_dotenv()

class Config:
    # ---------------------------------------------------------
    # Environment Mode
    # ---------------------------------------------------------
    RLS_ENV: str = os.getenv("RLS_ENV", "LOCAL")

    # ---------------------------------------------------------
    # Neo4j Configuration
    # ---------------------------------------------------------
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://neo4j:7687")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "")
    if not NEO4J_PASSWORD:
        raise ValueError(
            "Missing Neo4j password. Set NEO4J_PASSWORD in docker-compose or .env"
        )
    NEO4J_AUTH: Tuple[str, str] = (NEO4J_USER, NEO4J_PASSWORD)

    # ---------------------------------------------------------
    # ChromaDB
    # ---------------------------------------------------------
    CHROMA_HOST: str = os.getenv("CHROMA_HOST", "chromadb")
    CHROMA_PORT: int = int(os.getenv("CHROMA_PORT", "8000"))

    # ---------------------------------------------------------
    # LLM Service (OpenAI-Compatible)
    # ---------------------------------------------------------
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL_NAME", "")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "dummy-key")

    if not LLM_BASE_URL or not LLM_MODEL:
        raise ValueError(
            "Missing LLM config: LLM_BASE_URL and LLM_MODEL_NAME must be set."
        )

    # ---------------------------------------------------------
    # Spark
    # ---------------------------------------------------------
    SPARK_MASTER: str = os.getenv("SPARK_MASTER", "local[*]")
    if not SPARK_MASTER:
        raise ValueError("Missing SPARK_MASTER")

    # ---------------------------------------------------------
    # Data Paths
    # ---------------------------------------------------------
    RAW_DATA_PATH: str = os.getenv("RAW_DATA_PATH", "/data/raw")
    PROCESSED_DATA_PATH: str = os.getenv("PROCESSED_DATA_PATH", "/data/processed")

    # ---------------------------------------------------------
    # Orchestrator
    # ---------------------------------------------------------
    MAX_PATCH_LOOPS: int = int(os.getenv("MAX_PATCH_LOOPS", "3"))
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"


print(
    f"[Config] Mode={Config.RLS_ENV} | "
    f"Neo4j={Config.NEO4J_URI} | "
    f"Chroma={Config.CHROMA_HOST}:{Config.CHROMA_PORT} | "
    f"LLM={Config.LLM_BASE_URL} | "
    f"Spark={Config.SPARK_MASTER}"
)
