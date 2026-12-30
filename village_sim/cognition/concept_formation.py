from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Concept:
    """An emergent abstract concept formed from clustered beliefs."""

    name: str
    members: list[str] = field(default_factory=list)  # belief IDs
    prototype: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    usage_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "members": list(self.members),
            "prototype": dict(self.prototype),
            "confidence": self.confidence,
            "usage_count": self.usage_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Concept":
        return cls(
            name=str(data["name"]),
            members=list(data.get("members", [])),
            prototype=dict(data.get("prototype", {})),
            confidence=float(data.get("confidence", 0.0)),
            usage_count=int(data.get("usage_count", 0)),
        )


class ConceptHierarchy:
    """Hierarchical organisation of concepts (e.g. 'pericol' subsumes
    'agent_periculos', 'locatie_periculoasa')."""

    def __init__(self) -> None:
        self.concepts: dict[str, Concept] = {}
        self.parent_of: dict[str, str] = {}  # child -> parent
        self.children_of: dict[str, list[str]] = {}  # parent -> [children]

    def add(self, concept: Concept) -> None:
        self.concepts[concept.name] = concept

    def link(self, parent: str, child: str) -> None:
        if parent in self.concepts and child in self.concepts:
            self.parent_of[child] = parent
            self.children_of.setdefault(parent, []).append(child)

    def get_subsumers(self, name: str) -> list[str]:
        """Return all ancestors of a concept."""
        result = []
        current = name
        while current in self.parent_of:
            p = self.parent_of[current]
            result.append(p)
            current = p
        return result

    def get_subsumed(self, name: str) -> list[str]:
        """Return all descendants of a concept."""
        result = []
        queue = list(self.children_of.get(name, []))
        while queue:
            child = queue.pop(0)
            result.append(child)
            queue.extend(self.children_of.get(child, []))
        return result

    def find_matches(self, belief: dict[str, Any]) -> list[str]:
        """Find concepts whose prototype matches the given belief."""
        matches = []
        for name, concept in self.concepts.items():
            score = self._match_score(concept.prototype, belief)
            if score > 0.6:
                matches.append(name)
        return matches

    @staticmethod
    def _match_score(proto: dict[str, Any], belief: dict[str, Any]) -> float:
        keys = set(proto.keys()) & set(belief.keys())
        if not keys:
            return 0.0
        matches = sum(1 for k in keys if proto[k] == belief[k])
        return matches / len(keys)

    def state_dict(self) -> dict[str, Any]:
        return {
            "concepts": {k: v.to_dict() for k, v in self.concepts.items()},
            "parent_of": dict(self.parent_of),
            "children_of": {k: list(v) for k, v in self.children_of.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.concepts = {
            k: Concept.from_dict(v) for k, v in state.get("concepts", {}).items()
        }
        self.parent_of = dict(state.get("parent_of", {}))
        self.children_of = {k: list(v) for k, v in state.get("children_of", {}).items()}


class ConceptFormationEngine:
    """Phase 38: Emergent concept formation from clustered beliefs.

    Clusters beliefs by cosine similarity on embedding vectors, then
    crystallises concepts when coherence exceeds a threshold.
    """

    COHERENCE_THRESHOLD = 0.6
    MIN_BELIEFS_PER_CONCEPT = 3
    EMBEDDING_DIM = 8

    def __init__(self) -> None:
        self.hierarchy = ConceptHierarchy()
        self._belief_embeddings: dict[str, list[float]] = {}

    @staticmethod
    def _embed_belief(belief: dict[str, Any]) -> list[float]:
        """Simple deterministic embedding from S/P/O text."""
        s = str(belief.get("subject", "")).lower()
        p = str(belief.get("predicate", "")).lower()
        o = str(belief.get("object", "")).lower()

        # Simple character-level hash embedding
        vec = [0.0] * 8
        for i, ch in enumerate(s + p + o):
            vec[i % 8] += ord(ch) % 10 / 10.0
        # Normalise
        norm = math.sqrt(sum(x * x for x in vec)) + 1e-8
        return [x / norm for x in vec]

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        return max(-1.0, min(1.0, dot))

    def ingest_beliefs(self, beliefs: list[dict[str, Any]]) -> list[Concept]:
        """Ingest beliefs and return newly crystallised concepts."""
        new_concepts: list[Concept] = []

        for b in beliefs:
            bid = b.get(
                "belief_id",
                f"{b.get('subject')}:{b.get('predicate')}:{b.get('object')}",
            )
            self._belief_embeddings[bid] = self._embed_belief(b)

        # Greedy clustering: start with highest-confidence belief as seed
        remaining = dict.fromkeys(self._belief_embeddings)  # an ordered set
        for bid in sorted(
            remaining,
            key=lambda x: next(
                (
                    b.get("confidence", 0.5)
                    for b in beliefs
                    if f"{b.get('subject')}:{b.get('predicate')}:{b.get('object')}" == x
                ),
                0.5,
            ),
            reverse=True,
        ):
            if bid not in remaining:
                continue
            cluster = [bid]
            seed_emb = self._belief_embeddings[bid]
            for other in list(remaining):
                if other == bid:
                    continue
                sim = self._cosine(seed_emb, self._belief_embeddings[other])
                if sim > 0.7:
                    cluster.append(other)

            if len(cluster) >= self.MIN_BELIEFS_PER_CONCEPT:
                concept = self._crystallise(cluster, beliefs)
                if concept:
                    self.hierarchy.add(concept)
                    new_concepts.append(concept)
                    # Try to link to existing hierarchy
                    for existing in self.hierarchy.concepts:
                        if existing != concept.name:
                            if concept.name.startswith(existing):
                                self.hierarchy.link(existing, concept.name)
                            elif existing.startswith(concept.name):
                                self.hierarchy.link(concept.name, existing)

            for c in cluster:
                remaining.pop(c, None)

        return new_concepts

    def _crystallise(
        self, cluster: list[str], beliefs: list[dict[str, Any]]
    ) -> Concept | None:
        """Form a concept from a cluster of belief IDs."""
        cluster_beliefs = [
            b
            for b in beliefs
            if f"{b.get('subject')}:{b.get('predicate')}:{b.get('object')}" in cluster
        ]
        if not cluster_beliefs:
            return None

        # Extract common patterns
        predicates: dict[str, int] = {}
        objects: dict[str, int] = {}
        for b in cluster_beliefs:
            p = b.get("predicate", "")
            o = b.get("object", "")
            predicates[p] = predicates.get(p, 0) + 1
            objects[o] = objects.get(o, 0) + 1

        # Most common predicate + object define the concept
        if not predicates or not objects:
            return None

        top_pred = max(predicates.items(), key=lambda x: x[1])[0]
        top_obj = max(objects.items(), key=lambda x: x[1])[0]

        # Compute coherence
        embs = [self._belief_embeddings[bid] for bid in cluster]
        centroid = [
            sum(e[i] for e in embs) / len(embs) for i in range(self.EMBEDDING_DIM)
        ]
        distances = [1.0 - self._cosine(e, centroid) for e in embs]
        coherence = 1.0 - (sum(distances) / len(distances))

        if coherence < self.COHERENCE_THRESHOLD:
            return None

        name = f"concept_{top_pred}_{top_obj}"
        # Deduplicate
        base_name = name
        i = 1
        while name in self.hierarchy.concepts:
            name = f"{base_name}_{i}"
            i += 1

        prototype = {
            "predicate": top_pred,
            "object": top_obj,
            "coherence": round(coherence, 3),
        }

        avg_conf = sum(b.get("confidence", 0.5) for b in cluster_beliefs) / len(
            cluster_beliefs
        )

        return Concept(
            name=name,
            members=cluster,
            prototype=prototype,
            confidence=avg_conf,
        )

    def query(self, belief: dict[str, Any]) -> list[str]:
        """Return concept names that match a given belief."""
        return self.hierarchy.find_matches(belief)

    def state_dict(self) -> dict[str, Any]:
        return {
            "hierarchy": self.hierarchy.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.hierarchy.load_state_dict(state.get("hierarchy", {}))
