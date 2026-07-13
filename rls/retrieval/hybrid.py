"""Hybrid dual-channel retrieval — fuses BM25 (lexical) + dense (semantic) for RLS Text-RAG.

Implements the papers "hybrid of BM25 and dense embedding retrieval" as Reciprocal Rank Fusion
(RRF): each channel ranks the corpus; a documents fused score is Σ_channel 1/(rank+c). RRF is
rank-based so it needs no score calibration between the incomparable BM25 and cosine scales —
the standard, tuning-free way to combine a sparse and a dense retriever (Cormack et al. 2009).

Math essence: still kernel regression, but over a MIXTURE kernel K = Σ_c α_c K_c — a convex
combination of the sparse TF-IDF kernel and the dense cosine kernel. RRF is the rank-space
surrogate that sidesteps normalizing K_c to a common scale.

This is the retrieval half the published evals never used (they inlined BM25 only). Wiring this
into the RLS eval gives the papers actual dual-channel Text-RAG.
"""
from __future__ import annotations
from collections import defaultdict
from typing import Optional


class HybridRetriever:
    def __init__(self, fts_db: str, milvus_uri: str = None, device: str = "cuda",
                 rrf_c: int = 60):
        from rls.retrieval.pubmed_incremental import query as bm25_query
        from rls.retrieval.dense_kb import DenseKB
        self._bm25 = lambda q, k: bm25_query(fts_db, q, k)
        self._dense = DenseKB(milvus_uri=milvus_uri, device=device)
        self.c = rrf_c

    def retrieve(self, query: str, k: int = 5, per_channel: int = 20) -> list[str]:
        lex = self._bm25(query, per_channel)
        den = self._dense.retrieve(query, per_channel, max_chars=1000)
        scores: dict[str, float] = defaultdict(float)
        for rank, doc in enumerate(lex):
            scores[doc] += 1.0 / (self.c + rank)
        for rank, doc in enumerate(den):
            scores[doc] += 1.0 / (self.c + rank)
        ranked = sorted(scores, key=scores.get, reverse=True)
        return [d[:300] for d in ranked[:k]]
