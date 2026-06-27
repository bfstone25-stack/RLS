"""EvoKG — Evolving Medical Knowledge Graph (paper §3.2)."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class KGEdge:
    src: str
    rel: str
    dst: str
    tau_start: float  # validity interval start (unix timestamp)
    tau_end: float    # validity interval end
    q_src: float = 1.0   # source credibility
    r_cons: float = 1.0  # consistency with other evidence
    f_recency: float = 1.0
    status: str = 'active'  # active | deprecated | contested
    version: int = 1

    @property
    def omega(self) -> float:
        alpha, beta, gamma = 0.4, 0.3, 0.3
        return alpha * self.q_src + beta * self.r_cons + gamma * self.f_recency


class EvoKG:
    """Temporally-indexed, version-controlled medical knowledge graph."""

    def __init__(self):
        self._edges: List[KGEdge] = []
        self._version_counter = 1

    def add_edge(self, src: str, rel: str, dst: str,
                 tau_start: float, tau_end: float,
                 q_src: float = 1.0, r_cons: float = 1.0,
                 f_recency: float = 1.0) -> KGEdge:
        # Conflict resolution: if same (src,rel,dst) exists, compare omega
        existing = [e for e in self._edges if e.src == src and e.rel == rel and e.dst == dst and e.status == 'active']
        new_edge = KGEdge(src, rel, dst, tau_start, tau_end, q_src, r_cons, f_recency,
                          version=self._version_counter)
        self._version_counter += 1
        for e in existing:
            if new_edge.omega > e.omega:
                e.status = 'deprecated'
            else:
                new_edge.status = 'contested'
        self._edges.append(new_edge)
        return new_edge

    def temporal_query(self, ts: float, te: float) -> List[KGEdge]:
        """Return active edges whose validity overlaps [ts, te]."""
        return [e for e in self._edges
                if e.status == 'active' and e.tau_start <= te and e.tau_end >= ts]

    def get_subgraph(self, entities: List[str], ts: float, te: float) -> List[KGEdge]:
        """Min-Steiner approximation: edges connecting query entities within time window."""
        valid = self.temporal_query(ts, te)
        return [e for e in valid if e.src in entities or e.dst in entities]

    def resolve_conflicts(self) -> int:
        """Re-evaluate contested edges and promote best by omega. Returns resolved count."""
        resolved = 0
        groups: Dict[Tuple, List[KGEdge]] = {}
        for e in self._edges:
            key = (e.src, e.rel, e.dst)
            groups.setdefault(key, []).append(e)
        for key, group in groups.items():
            active = [e for e in group if e.status in ('active', 'contested')]
            if len(active) > 1:
                best = max(active, key=lambda e: e.omega)
                for e in active:
                    if e is not best:
                        e.status = 'deprecated'
                        resolved += 1
                best.status = 'active'
        return resolved

    def stats(self) -> Dict:
        active = sum(1 for e in self._edges if e.status == 'active')
        deprecated = sum(1 for e in self._edges if e.status == 'deprecated')
        return {'total': len(self._edges), 'active': active, 'deprecated': deprecated}
