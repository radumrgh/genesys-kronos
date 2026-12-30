from __future__ import annotations

from typing import Any


class RelationalStructure:
    """A graph of typed relations representing a domain."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.nodes: set[str] = set()
        self.edges: list[dict[str, Any]] = []  # {source, target, type, label}

    def add_node(self, node: str) -> None:
        self.nodes.add(node)

    def add_edge(
        self, source: str, target: str, edge_type: str, label: str = ""
    ) -> None:
        self.nodes.add(source)
        self.nodes.add(target)
        self.edges.append(
            {
                "source": source,
                "target": target,
                "type": edge_type,
                "label": label,
            }
        )

    def relations_of(self, node: str) -> list[dict[str, Any]]:
        return [e for e in self.edges if e["source"] == node or e["target"] == node]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "nodes": sorted(self.nodes),
            "edges": list(self.edges),
        }


class AlignmentMapper:
    """Finds structural alignments between two relational structures."""

    def __init__(self) -> None:
        self.mapping: dict[str, str] = {}  # source_node -> target_node
        self.score = 0.0

    def align(self, source: RelationalStructure, target: RelationalStructure) -> float:
        """Greedily align nodes by matching relation patterns.

        Returns alignment quality score 0-1.
        """
        self.mapping.clear()
        matched_target = set()

        # Sort source nodes by number of relations (more connected first)
        src_nodes = sorted(
            sorted(source.nodes),
            key=lambda n: len(source.relations_of(n)),
            reverse=True,
        )

        for sn in src_nodes:
            best_tn = None
            best_score = -1.0
            sr = source.relations_of(sn)
            for tn in sorted(target.nodes):
                if tn in matched_target:
                    continue
                tr = target.relations_of(tn)
                score = self._relation_match_score(sr, tr)
                if score > best_score:
                    best_score = score
                    best_tn = tn
            if best_tn and best_score > 0.3:
                self.mapping[sn] = best_tn
                matched_target.add(best_tn)

        # Compute overall alignment score
        total_possible = min(len(source.nodes), len(target.nodes))
        if total_possible == 0:
            self.score = 0.0
            return 0.0

        # Score based on mapped nodes + relation preservation
        node_score = len(self.mapping) / total_possible
        rel_score = self._relation_preservation_score(source, target)
        self.score = 0.5 * node_score + 0.5 * rel_score
        return self.score

    @staticmethod
    def _relation_match_score(
        rels_a: list[dict[str, Any]], rels_b: list[dict[str, Any]]
    ) -> float:
        if not rels_a or not rels_b:
            return 0.0
        types_a = {r["type"] for r in rels_a}
        types_b = {r["type"] for r in rels_b}
        overlap = len(types_a & types_b)
        union = len(types_a | types_b)
        return overlap / union if union > 0 else 0.0

    def _relation_preservation_score(
        self, source: RelationalStructure, target: RelationalStructure
    ) -> float:
        preserved = 0
        total = 0
        for e in source.edges:
            total += 1
            s_src = self.mapping.get(e["source"])
            s_tgt = self.mapping.get(e["target"])
            if s_src and s_tgt:
                # Check if a corresponding edge exists in target
                for te in target.edges:
                    if (
                        te["source"] == s_src
                        and te["target"] == s_tgt
                        and te["type"] == e["type"]
                    ):
                        preserved += 1
                        break
        return preserved / total if total > 0 else 0.0


class StructuralAnalogyEngine:
    """Phase 41: Structural analogy via Gentner-like structure mapping.

    Replaces simple Jaccard overlap with relational-structure alignment.
    """

    def __init__(self) -> None:
        self.structures: dict[str, RelationalStructure] = {}

    def register_domain(self, name: str, structure: RelationalStructure) -> None:
        self.structures[name] = structure

    def build_from_beliefs(
        self, name: str, beliefs: list[dict[str, Any]]
    ) -> RelationalStructure:
        """Build a relational structure from a list of beliefs."""
        rs = RelationalStructure(name)
        for b in beliefs:
            subj = str(b.get("subject", ""))
            pred = str(b.get("predicate", ""))
            obj = str(b.get("object", ""))
            if subj and pred and obj:
                rs.add_edge(subj, obj, "predicate", pred)
        return rs

    def find_analogy(self, source_name: str, target_name: str) -> dict[str, Any] | None:
        """Find structural analogy between two domains.

        Returns mapping + candidate inferences, or None if alignment
        quality is too low.
        """
        source = self.structures.get(source_name)
        target = self.structures.get(target_name)
        if not source or not target:
            return None

        mapper = AlignmentMapper()
        score = mapper.align(source, target)
        if score < 0.3:
            return None

        # Generate candidate inferences
        inferences = []
        for e in source.edges:
            s_src = mapper.mapping.get(e["source"])
            s_tgt = mapper.mapping.get(e["target"])
            if s_src and s_tgt:
                # Check if target already has this relation
                has_relation = any(
                    te["source"] == s_src
                    and te["target"] == s_tgt
                    and te["type"] == e["type"]
                    for te in target.edges
                )
                if not has_relation:
                    inferences.append(
                        {
                            "source_edge": e,
                            "projected_to": (s_src, s_tgt),
                            "confidence": score,
                        }
                    )

        return {
            "alignment_score": score,
            "mapping": dict(mapper.mapping),
            "candidate_inferences": inferences,
        }

    def cross_domain_transfer(
        self,
        source_domain: str,
        target_domain: str,
        min_score: float = 0.4,
    ) -> list[dict[str, Any]]:
        """Transfer patterns from source to target domain.

        Returns list of transferable inferences.
        """
        result = self.find_analogy(source_domain, target_domain)
        if result is None or result["alignment_score"] < min_score:
            return []
        return result["candidate_inferences"]
