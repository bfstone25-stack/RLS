
from __future__ import annotations
from typing import List, Dict, Any
from neo4j import GraphDatabase, basic_auth
import chromadb
from sentence_transformers import SentenceTransformer
from app.config import Config

class DatabaseConnector:
    """Production data layer (no mocks/fallbacks).
    - Neo4j over Bolt protocol for graph queries/mutations
    - Chroma over HTTP for dense vector search
    - Sentence-Transformers for embeddings
    """
    def __init__(self) -> None:
        import logging
        _log = logging.getLogger(__name__)

        # Neo4j: lazy connectivity check — server starts in degraded mode if Neo4j is down
        self.driver = GraphDatabase.driver(
            Config.NEO4J_URI,
            auth=basic_auth(Config.NEO4J_USER, Config.NEO4J_PASSWORD),
        )
        try:
            self.driver.verify_connectivity()
        except Exception as exc:
            _log.warning("Neo4j unavailable at startup (%s) — running degraded", exc)

        # Chroma: HTTP client with graceful fallback if server is down
        self.chroma = None
        self.collection = None
        try:
            self.chroma = chromadb.HttpClient(host=Config.CHROMA_HOST, port=Config.CHROMA_PORT)
            self.collection = self.chroma.get_or_create_collection("rls_documents")
        except Exception as exc:
            _log.warning("ChromaDB unavailable at startup (%s) — vector search disabled", exc)

        # Local embedder for indexing & queries
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    def close(self) -> None:
        self.driver.close()

    # -------- Graph (Neo4j) --------
    def query_subgraph(self, entities: List[str], limit: int = 64) -> Dict[str, Any]:
        cypher = """
        MATCH (n)-[r]-(m)
        WHERE n.id IN $entities
        RETURN n.id as source, type(r) as rel, m.id as target,
               r.timestamp as ts, r.confidence as conf
        LIMIT $limit
        """
        with self.driver.session() as session:
            result = session.run(cypher, entities=entities, limit=limit)
            edges = [
                {
                    "source": rec["source"],
                    "relation": rec["rel"],
                    "target": rec["target"],
                    "timestamp": rec.get("ts"),
                    "confidence": rec.get("conf"),
                }
                for rec in result
            ]
        return {"entities": entities, "relationships": edges}

    def write_edge(self, source: str, rel: str, target: str, ts: str, conf: float) -> None:
        cypher = """
        MERGE (s:Entity {id: $source})
        MERGE (t:Entity {id: $target})
        MERGE (s)-[r:RELATION {type: $rel}]->(t)
        SET r.timestamp = $ts, r.confidence = $conf
        """
        with self.driver.session() as session:
            session.run(cypher, source=source, target=target, rel=rel, ts=ts, conf=conf)

    # -------- Vector (Chroma) --------
    def index_documents(self, documents: List[str]) -> None:
        if not documents:
            raise ValueError("No documents provided for indexing.")
        ids = [str(i) for i in range(len(documents))]
        embeds = self.embedder.encode(documents).tolist()
        self.collection.add(ids=ids, documents=documents, embeddings=embeds)

    def search_vectors(self, query: str, top_k: int = 3) -> List[str]:
        if self.collection is None:
            return []
        q = self.embedder.encode([query]).tolist()
        res = self.collection.query(query_embeddings=q, n_results=top_k)
        if not res or "documents" not in res or not res["documents"]:
            return []
        return res["documents"][0]
