from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SocialEdge:
    """A weighted, typed edge in the social network."""

    source: str
    target: str
    edge_type: str  # e.g., "trust", "family", "trade", "conflict"
    weight: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class SocialNetworkGraph:
    """Graph representation of agent relationships with PageRank-like reputation
    propagation and community detection.
    """

    DAMPING = 0.85
    ITERATIONS = 20
    CONVERGENCE_EPS = 1e-4

    def __init__(self) -> None:
        self._nodes: set[str] = set()
        self._edges: dict[tuple[str, str], SocialEdge] = {}
        self._outgoing: dict[str, list[str]] = {}
        self._incoming: dict[str, list[str]] = {}
        self._pagerank: dict[str, float] = {}
        self._communities: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def add_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        weight: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add or update a directed edge."""
        self._nodes.add(source)
        self._nodes.add(target)
        key = (source, target)
        self._edges[key] = SocialEdge(
            source=source,
            target=target,
            edge_type=edge_type,
            weight=weight,
            metadata=metadata or {},
        )
        if target not in self._outgoing.setdefault(source, []):
            self._outgoing[source].append(target)
        if source not in self._incoming.setdefault(target, []):
            self._incoming[target].append(source)
        # Invalidate caches
        self._pagerank = {}
        self._communities = {}

    def remove_edge(self, source: str, target: str) -> None:
        key = (source, target)
        if key in self._edges:
            del self._edges[key]
            if source in self._outgoing and target in self._outgoing[source]:
                self._outgoing[source].remove(target)
            if target in self._incoming and source in self._incoming[target]:
                self._incoming[target].remove(source)
            self._pagerank = {}
            self._communities = {}

    def get_edge(self, source: str, target: str) -> SocialEdge | None:
        return self._edges.get((source, target))

    def get_edges_from(self, source: str) -> list[SocialEdge]:
        targets = self._outgoing.get(source, [])
        return [self._edges[(source, t)] for t in targets if (source, t) in self._edges]

    def get_edges_to(self, target: str) -> list[SocialEdge]:
        sources = self._incoming.get(target, [])
        return [self._edges[(s, target)] for s in sources if (s, target) in self._edges]

    # ------------------------------------------------------------------
    # PageRank reputation
    # ------------------------------------------------------------------

    def compute_pagerank(self) -> dict[str, float]:
        """Run PageRank on the social graph using trust/family edges as links.

        Higher rank = more central / more trusted in the village.
        """
        if self._pagerank:
            return dict(self._pagerank)

        n = len(self._nodes)
        if n == 0:
            return {}

        nodes = list(self._nodes)
        rank = {node: 1.0 / n for node in nodes}

        for _ in range(self.ITERATIONS):
            new_rank: dict[str, float] = {}
            delta = 0.0
            for node in nodes:
                incoming_score = 0.0
                for src in self._incoming.get(node, []):
                    edge = self._edges.get((src, node))
                    if edge is None:
                        continue
                    if edge.edge_type == "resentment":
                        continue
                    out_degree = len(self._outgoing.get(src, []))
                    if out_degree == 0:
                        continue
                    # Weighted PageRank: use edge weight as link strength
                    incoming_score += rank[src] * edge.weight / out_degree
                new_rank[node] = (1 - self.DAMPING) / n + self.DAMPING * incoming_score
                delta = max(delta, abs(new_rank[node] - rank[node]))
            rank = new_rank
            if delta < self.CONVERGENCE_EPS:
                break

        self._pagerank = rank
        return dict(rank)

    def get_reputation(self, agent_id: str) -> float:
        """Return the PageRank-derived reputation for an agent."""
        if not self._pagerank:
            self.compute_pagerank()
        return self._pagerank.get(agent_id, 0.0)

    # ------------------------------------------------------------------
    # Community detection (label propagation)
    # ------------------------------------------------------------------

    def detect_communities(self) -> dict[str, int]:
        """Simple label propagation for community detection.

        Agents are grouped by the dominant community label of their
        strongly-connected neighbors.
        """
        if self._communities:
            return dict(self._communities)

        nodes = list(self._nodes)
        if not nodes:
            return {}

        # Initialize each node with its own label
        labels = {node: i for i, node in enumerate(nodes)}

        for _ in range(self.ITERATIONS):
            updated = False
            for node in nodes:
                neighbor_labels: dict[int, float] = {}
                for src in self._incoming.get(node, []):
                    edge = self._edges.get((src, node))
                    if edge is None:
                        continue
                    lbl = labels[src]
                    neighbor_labels[lbl] = neighbor_labels.get(lbl, 0.0) + edge.weight
                for tgt in self._outgoing.get(node, []):
                    edge = self._edges.get((node, tgt))
                    if edge is None:
                        continue
                    lbl = labels[tgt]
                    neighbor_labels[lbl] = neighbor_labels.get(lbl, 0.0) + edge.weight

                if neighbor_labels:
                    best_label = max(neighbor_labels.items(), key=lambda x: x[1])[0]
                    if labels[node] != best_label:
                        labels[node] = best_label
                        updated = True
            if not updated:
                break

        # Normalize labels to 0..k-1
        unique = sorted(set(labels.values()))
        remap = {old: new for new, old in enumerate(unique)}
        self._communities = {node: remap[lbl] for node, lbl in labels.items()}
        return dict(self._communities)

    def get_community(self, agent_id: str) -> int | None:
        if not self._communities:
            self.detect_communities()
        return self._communities.get(agent_id)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def clustering_coefficient(self, agent_id: str) -> float:
        """Local clustering coefficient for an agent."""
        neighbors = set(self._outgoing.get(agent_id, []))
        neighbors |= set(self._incoming.get(agent_id, []))
        if len(neighbors) < 2:
            return 0.0

        triangles = 0
        neighbor_list = list(neighbors)
        for i in range(len(neighbor_list)):
            for j in range(i + 1, len(neighbor_list)):
                a, b = neighbor_list[i], neighbor_list[j]
                if (a, b) in self._edges or (b, a) in self._edges:
                    triangles += 1

        max_possible = len(neighbor_list) * (len(neighbor_list) - 1) / 2
        return triangles / max_possible if max_possible > 0 else 0.0

    def degree_centrality(self, agent_id: str) -> int:
        out_deg = len(self._outgoing.get(agent_id, []))
        in_deg = len(self._incoming.get(agent_id, []))
        return out_deg + in_deg

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self._nodes),
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "type": e.edge_type,
                    "weight": e.weight,
                }
                for e in self._edges.values()
            ],
            "pagerank": self.compute_pagerank(),
            "communities": self.detect_communities(),
        }
