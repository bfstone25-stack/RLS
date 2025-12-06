
from __future__ import annotations
from typing import Dict, Any
from app.database import DatabaseConnector
from app.llm_service import LLMService
from app.symbolic_layer import SymbolicLayer
from app.config import Config

class Orchestrator:
    """Wires LLM + VectorRAG + GraphRAG + Symbolic verification."""
    def __init__(self) -> None:
        self.db = DatabaseConnector()
        self.llm = LLMService()
        self.sym = SymbolicLayer()

    def answer(self, question: str) -> Dict[str, Any]:
        docs = self.db.search_vectors(question, top_k=3)
        evidence_text = "\n---\n".join(docs)

        # Heuristic: treat alphanumeric tokens as candidate IDs for subgraph fetch
        tokens = [t for t in question.replace(",", " ").split() if t.isalnum() and len(t) > 2]
        subgraph = self.db.query_subgraph(tokens[:5])

        draft = self.llm.cot(question, evidence_text)

        patches = 0
        text = draft
        valid = True
        while patches < Config.MAX_PATCH_LOOPS:
            report = self.sym.verify(text, subgraph)
            valid = report["is_valid"]
            if valid:
                break
            text = self.llm.cot(question, evidence_text, feedback=report["patch_instruction"])
            patches += 1

        return {
            "question": question,
            "answer": text,
            "evidence": docs,
            "graph": subgraph,
            "patches": patches,
            "valid": valid,
        }

    def close(self) -> None:
        self.db.close()
