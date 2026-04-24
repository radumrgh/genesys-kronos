from __future__ import annotations

import pytest

from village_sim.cognition.concept_formation import (
    ConceptFormationEngine,
    Concept,
    ConceptHierarchy,
)


class TestConceptFormation:
    def test_embed_belief_deterministic(self):
        engine = ConceptFormationEngine()
        b = {"subject": "forest", "predicate": "is", "object": "dangerous"}
        e1 = engine._embed_belief(b)
        e2 = engine._embed_belief(b)
        assert e1 == e2
        assert len(e1) == engine.EMBEDDING_DIM

    def test_cosine_similarity_same_belief(self):
        engine = ConceptFormationEngine()
        b = {"subject": "forest", "predicate": "is", "object": "dangerous"}
        e = engine._embed_belief(b)
        sim = engine._cosine(e, e)
        assert sim == pytest.approx(1.0, rel=0.01)

    def test_ingest_beliefs_creates_concept(self):
        engine = ConceptFormationEngine()
        beliefs = [
            {
                "subject": "forest",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.8,
            },
            {
                "subject": "field",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.7,
            },
            {
                "subject": "quarry",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.9,
            },
        ]
        concepts = engine.ingest_beliefs(beliefs)
        assert len(concepts) >= 1
        assert concepts[0].name.startswith("concept_")
        assert len(concepts[0].members) >= 2

    def test_concept_has_prototype(self):
        engine = ConceptFormationEngine()
        beliefs = [
            {
                "subject": "forest",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.8,
            },
            {
                "subject": "field",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.7,
            },
            {
                "subject": "quarry",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.9,
            },
        ]
        concepts = engine.ingest_beliefs(beliefs)
        assert concepts[0].prototype["object"] == "dangerous"

    def test_hierarchy_add_and_link(self):
        h = ConceptHierarchy()
        h.add(
            Concept(
                name="pericol",
                members=["a", "b"],
                prototype={"p": "is", "o": "dangerous"},
            )
        )
        h.add(
            Concept(
                name="agent_periculos",
                members=["c"],
                prototype={"p": "is", "o": "dangerous"},
            )
        )
        h.link("pericol", "agent_periculos")
        assert h.get_subsumers("agent_periculos") == ["pericol"]
        assert h.get_subsumed("pericol") == ["agent_periculos"]

    def test_hierarchy_find_matches(self):
        h = ConceptHierarchy()
        h.add(
            Concept(
                name="danger",
                members=["a"],
                prototype={"predicate": "is", "object": "dangerous"},
            )
        )
        matches = h.find_matches(
            {"predicate": "is", "object": "dangerous", "confidence": 0.5}
        )
        assert "danger" in matches

    def test_concept_to_dict_roundtrip(self):
        c = Concept(
            name="test", members=["a", "b"], prototype={"p": "is"}, confidence=0.8
        )
        d = c.to_dict()
        restored = Concept.from_dict(d)
        assert restored.name == c.name
        assert restored.members == c.members
        assert restored.confidence == c.confidence

    def test_concept_usage_count(self):
        engine = ConceptFormationEngine()
        h = ConceptHierarchy()
        h.add(
            Concept(
                name="test",
                members=["a"],
                prototype={"predicate": "is", "object": "dangerous"},
            )
        )
        engine.hierarchy = h
        # Simulate query
        concept = h.concepts["test"]
        assert concept.usage_count == 0
        concept.usage_count += 1
        assert concept.usage_count == 1

    def test_no_concept_when_too_few_beliefs(self):
        engine = ConceptFormationEngine()
        beliefs = [
            {
                "subject": "forest",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.8,
            },
        ]
        concepts = engine.ingest_beliefs(beliefs)
        assert len(concepts) == 0

    def test_query_existing_concept(self):
        engine = ConceptFormationEngine()
        beliefs = [
            {
                "subject": "forest",
                "predicate": "is",
                "object": "safe",
                "confidence": 0.8,
            },
            {
                "subject": "field",
                "predicate": "is",
                "object": "safe",
                "confidence": 0.7,
            },
            {"subject": "well", "predicate": "is", "object": "safe", "confidence": 0.9},
        ]
        engine.ingest_beliefs(beliefs)
        matches = engine.query({"predicate": "is", "object": "safe"})
        assert len(matches) >= 1

    def test_state_dict_roundtrip(self):
        engine = ConceptFormationEngine()
        beliefs = [
            {
                "subject": "forest",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.8,
            },
            {
                "subject": "field",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.7,
            },
            {
                "subject": "quarry",
                "predicate": "is",
                "object": "dangerous",
                "confidence": 0.9,
            },
        ]
        engine.ingest_beliefs(beliefs)
        state = engine.state_dict()
        engine2 = ConceptFormationEngine()
        engine2.load_state_dict(state)
        assert len(engine2.hierarchy.concepts) == len(engine.hierarchy.concepts)
