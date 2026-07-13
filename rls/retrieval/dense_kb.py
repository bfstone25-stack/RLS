"""Dense retrieval channel — RLS Text-RAG, the semantic half of the papers dual channel.

The papers Text-RAG is "a hybrid of BM25 and dense embedding retrieval (e.g. bge-m3)".
[[pubmed_incremental]] already provides the lexical (BM25/FTS5) half; this module adds the
dense half: encode abstracts with a US open embedding model (nomic-embed-text-v1.5, replacing
the papers Chinese bge-m3 per the US-models-only policy) into Milvus, and do cosine-kNN search.

Math essence: both channels are kernel regression v̂(q)=Σᵢ wᵢ(q)·vᵢ with wᵢ∝K(q,kᵢ). BM25 uses
a sparse hand-crafted TF-IDF kernel over bag-of-words; this module uses a learned dense kernel
K=cosine over a low-dim manifold. Fusing them (see hybrid.py) is combining a sparse and a dense
kernel — complementary failure modes (exact-term match vs semantic paraphrase).
"""
from __future__ import annotations
import os
from typing import Iterable, Optional

_MODEL = "nomic-ai/nomic-embed-text-v1.5"   # US open (Nomic AI); 768-dim; Apache-2.0
_DIM = 768
_COLL = "pubmed_dense"


class DenseKB:
    def __init__(self, milvus_uri: str = None, model_name: str = _MODEL, device: str = "cuda"):
        from pymilvus import MilvusClient
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, trust_remote_code=True, device=device)
        uri = milvus_uri or os.getenv("MILVUS_URI", "http://localhost:19530")
        self.client = MilvusClient(uri=uri)
        if not self.client.has_collection(_COLL):
            self.client.create_collection(_COLL, dimension=_DIM, metric_type="COSINE",
                                          auto_id=True)

    def _embed(self, texts, prefix):
        # nomic requires task prefixes: search_document: for corpus, search_query: for queries
        return self.model.encode([f"{prefix} {t}" for t in texts], normalize_embeddings=True,
                                 batch_size=64, show_progress_bar=False)

    def index(self, abstracts: Iterable[str], batch: int = 256) -> int:
        buf, n = [], 0
        def flush():
            nonlocal buf, n
            if not buf: return
            vecs = self._embed(buf, "search_document:")
            self.client.insert(_COLL, [{"vector": v.tolist(), "text": t[:1000]}
                                       for v, t in zip(vecs, buf)])
            n += len(buf); buf = []
        for a in abstracts:
            buf.append(a)
            if len(buf) >= batch: flush()
        flush()
        return n

    def retrieve(self, query: str, k: int = 5, max_chars: int = 300) -> list[str]:
        qv = self._embed([query], "search_query:")[0]
        hits = self.client.search(_COLL, data=[qv.tolist()], limit=k,
                                  output_fields=["text"])[0]
        return [h["entity"]["text"][:max_chars] for h in hits]
