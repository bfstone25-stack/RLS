"""PubMed knowledge retrieval — RLS Stage 1 (Text-RAG), paper-faithful.

Reproduces the RLS paper's retrieval stage: ground the LLM in retrieved KNOWLEDGE (real PubMed
abstracts), not few-shot exemplars. exp014/exp019 established the distinction empirically:

  exemplar retrieval (similar solved Q&A as few-shot) : MedQA +5   over direct  (format help)
  knowledge retrieval (real PubMed abstracts)         : MedQA +20  over direct  (43.3 -> 63.3)

The 4x gap is the paper's core thesis in miniature: retrieval value comes from KNOWLEDGE
grounding, letting a 3.8B model reach ~mid-range fine-tuned-13B MedQA territory ("small model +
retrieval ≈ larger static model"). Indexed 20k abstracts from one PubMed shard; full-corpus
(30M abstracts via a vector index) is the obvious future scale-up.
"""
from __future__ import annotations
import gzip
import math
import re
from collections import Counter
from typing import Callable, Iterable, Optional


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(s).lower())


def parse_pubmed_abstracts(xml_bytes: bytes, min_len: int = 80,
                           limit: Optional[int] = None) -> list[str]:
    """Extract <AbstractText> bodies from a (gzipped) PubMed baseline XML shard."""
    raw = gzip.decompress(xml_bytes).decode("utf-8", "ignore")
    out = []
    for a in re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", raw, re.S):
        a = re.sub(r"\s+", " ", a).strip()
        if len(a) >= min_len:
            out.append(a)
            if limit and len(out) >= limit:
                break
    return out


class PubMedKB:
    """BM25 knowledge index over PubMed abstracts (ANN/bge-m3 proxy in the paper)."""

    def __init__(self, abstracts: Iterable[str]):
        self.docs = list(abstracts)
        self._tok = [_tokens(d) for d in self.docs]
        self.n = len(self.docs)
        self.avg = sum(map(len, self._tok)) / max(self.n, 1)
        self.df: Counter[str] = Counter()
        for d in self._tok:
            for w in set(d):
                self.df[w] += 1

    def retrieve(self, query: str, k: int = 3, max_chars: int = 300) -> list[str]:
        q = _tokens(query)
        scores = []
        for d in self._tok:
            tf = Counter(d)
            s = 0.0
            for w in q:
                if w not in tf:
                    continue
                idf = math.log(1 + (self.n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += idf * tf[w] * 2.5 / (tf[w] + 1.5 * (1 - 0.75 + 0.75 * len(d) / self.avg))
            scores.append(s)
        order = sorted(range(self.n), key=lambda i: -scores[i])[:k]
        return [self.docs[i][:max_chars] for i in order]

    def answer(self, question: str, options_block: str,
               llm: Callable[[str], str], k: int = 3) -> str:
        """Retrieve knowledge, then answer grounded in it (Stage 1 -> Stage 2 handoff)."""
        ev = "\n".join(f"- {a}" for a in self.retrieve(question, k))
        prompt = (f"Relevant medical literature:\n{ev}\n\n"
                  f"Using the literature, answer with only the letter.\n"
                  f"Question: {question}\n{options_block}\nAnswer:")
        return llm(prompt)
