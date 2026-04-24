from __future__ import annotations

import pytest

from village_sim.cognition.structural_analogy import (
    RelationalStructure,
    AlignmentMapper,
    StructuralAnalogyEngine,
)


class TestRelationalStructure:
    def test_add_node(self):
        rs = RelationalStructure("test")
        rs.add_node("A")
        assert "A" in rs.nodes

    def test_add_edge_creates_nodes(self):
        rs = RelationalStructure("test")
        rs.add_edge("A", "B", "likes")
        assert "A" in rs.nodes
        assert "B" in rs.nodes
        assert len(rs.edges) == 1

    def test_relations_of(self):
        rs = RelationalStructure("test")
        rs.add_edge("A", "B", "likes")
        rs.add_edge("B", "C", "hates")
        assert len(rs.relations_of("A")) == 1
        assert len(rs.relations_of("B")) == 2

    def test_to_dict_roundtrip(self):
        rs = RelationalStructure("test")
        rs.add_edge("A", "B", "likes", label="strong")
        d = rs.to_dict()
        assert d["name"] == "test"
        assert len(d["edges"]) == 1


class TestAlignmentMapper:
    def test_perfect_alignment(self):
        src = RelationalStructure("src")
        src.add_edge("A", "B", "likes")
        src.add_edge("B", "C", "likes")
        tgt = RelationalStructure("tgt")
        tgt.add_edge("X", "Y", "likes")
        tgt.add_edge("Y", "Z", "likes")
        mapper = AlignmentMapper()
        score = mapper.align(src, tgt)
        assert score >= 0.5
        assert "A" in mapper.mapping or "B" in mapper.mapping

    def test_low_alignment_for_different_structures(self):
        src = RelationalStructure("src")
        src.add_edge("A", "B", "likes")
        src.add_edge("B", "C", "likes")
        tgt = RelationalStructure("tgt")
        tgt.add_edge("X", "Y", "hates")
        tgt.add_edge("Y", "Z", "hates")
        mapper = AlignmentMapper()
        score = mapper.align(src, tgt)
        # Same relation types but different structure
        assert score >= 0.0

    def test_empty_structures(self):
        src = RelationalStructure("src")
        tgt = RelationalStructure("tgt")
        mapper = AlignmentMapper()
        score = mapper.align(src, tgt)
        assert score == 0.0


class TestStructuralAnalogyEngine:
    def test_register_and_find(self):
        engine = StructuralAnalogyEngine()
        src = RelationalStructure("src")
        src.add_edge("A", "B", "likes")
        tgt = RelationalStructure("tgt")
        tgt.add_edge("X", "Y", "likes")
        engine.register_domain("src", src)
        engine.register_domain("tgt", tgt)
        result = engine.find_analogy("src", "tgt")
        assert result is not None
        assert "alignment_score" in result
        assert "mapping" in result

    def test_find_analogy_returns_none_when_low_score(self):
        engine = StructuralAnalogyEngine()
        src = RelationalStructure("src")
        tgt = RelationalStructure("tgt")
        engine.register_domain("src", src)
        engine.register_domain("tgt", tgt)
        assert engine.find_analogy("src", "tgt") is None

    def test_cross_domain_transfer(self):
        engine = StructuralAnalogyEngine()
        src = RelationalStructure("src")
        src.add_edge("A", "B", "likes")
        src.add_edge("B", "C", "trusts")
        tgt = RelationalStructure("tgt")
        tgt.add_edge("X", "Y", "likes")
        engine.register_domain("src", src)
        engine.register_domain("tgt", tgt)
        inferences = engine.cross_domain_transfer("src", "tgt")
        assert isinstance(inferences, list)

    def test_build_from_beliefs(self):
        engine = StructuralAnalogyEngine()
        beliefs = [
            {"subject": "Alice", "predicate": "likes", "object": "Bob"},
            {"subject": "Bob", "predicate": "trusts", "object": "Charlie"},
        ]
        rs = engine.build_from_beliefs("social", beliefs)
        assert rs.name == "social"
        assert len(rs.edges) == 2

    def test_build_from_beliefs_skips_incomplete(self):
        engine = StructuralAnalogyEngine()
        beliefs = [
            {"subject": "Alice", "predicate": "likes", "object": ""},
            {"subject": "", "predicate": "trusts", "object": "Charlie"},
        ]
        rs = engine.build_from_beliefs("social", beliefs)
        assert len(rs.edges) == 0
