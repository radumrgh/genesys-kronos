from __future__ import annotations

import random

from village_sim.cognition.language import (
    CompositionalTokenGenerator,
    TYPE_AGENT,
    TYPE_LOCATION,
    TYPE_RESOURCE,
    TYPE_STATE,
    TYPE_RELATION,
)
from village_sim.cognition.symbolic_nl import SymbolicNLGenerator
from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition


class MockBelief:
    def __init__(self, subject, predicate, object, confidence=0.8):
        self.subject = subject
        self.predicate = predicate
        self.object = object
        self.confidence = confidence


class MockSensoryField:
    class Cell:
        def __init__(self, terrain=None, resources=None):
            self.terrain = terrain
            self.resources = resources or []

    def __init__(self, grid):
        self.grid = grid


class TestCompositionalLanguage:
    def _make_agent(self, name="Test", **overrides) -> AgentState:
        defaults = {
            "agent_id": f"agent_{name}",
            "name": name,
            "home_key": "house",
            "role": "balanced",
            "position": GridPosition(1, 1),
            "energy": 0.5,
            "hunger": 0.5,
            "fatigue": 0.5,
            "fear": 0.1,
            "curiosity": 0.6,
            "calm": 0.8,
        }
        defaults.update(overrides)
        return AgentState(**defaults)

    def test_type_check_valid_composition(self):
        gen = CompositionalTokenGenerator(random.Random(42))
        assert gen._type_check_composition(TYPE_LOCATION, TYPE_RELATION, TYPE_STATE)
        assert gen._type_check_composition(TYPE_AGENT, TYPE_RELATION, TYPE_STATE)
        assert gen._type_check_composition(TYPE_RESOURCE, TYPE_RELATION, TYPE_STATE)
        assert gen._type_check_composition(TYPE_LOCATION, TYPE_RELATION, TYPE_LOCATION)

    def test_type_check_invalid_composition(self):
        gen = CompositionalTokenGenerator(random.Random(42))
        # Predicate must be RELATION
        assert not gen._type_check_composition(TYPE_LOCATION, TYPE_STATE, TYPE_STATE)
        # AGENT cannot relate to RESOURCE directly
        assert not gen._type_check_composition(TYPE_AGENT, TYPE_RELATION, TYPE_RESOURCE)

    def test_grounded_atoms_from_beliefs(self):
        gen = CompositionalTokenGenerator(random.Random(42))
        agent = self._make_agent()
        agent.beliefs = {
            ("forest", "is", "dangerous"): MockBelief("forest", "is", "dangerous", 0.9),
        }

        grounded = gen._resolve_grounded_atoms(agent)
        assert "forest" in grounded["subjects"]
        assert "dangerous" in grounded["objects"]

    def test_grounded_atoms_from_sensory_field(self):
        gen = CompositionalTokenGenerator(random.Random(42))
        agent = self._make_agent()
        agent.sensory_field = MockSensoryField(
            grid=[
                [MockSensoryField.Cell(terrain="forest", resources=["wood"])],
            ]
        )

        grounded = gen._resolve_grounded_atoms(agent)
        assert "forest" in grounded["subjects"]
        assert "wood" in grounded["subjects"]

    def test_grounded_atoms_from_social(self):
        gen = CompositionalTokenGenerator(random.Random(42))
        agent = self._make_agent()
        agent.trust = {"Alice": 0.7}
        agent.attachment = {"Bob": 0.5}

        grounded = gen._resolve_grounded_atoms(agent)
        assert "Alice" in grounded["subjects"]
        assert "Bob" in grounded["subjects"]

    def test_nl_generator_from_tokens(self):
        gen = SymbolicNLGenerator("test")
        tokens = [
            {"s": "forest", "p": "is", "o": "dangerous"},
            {"s": "well", "p": "has", "o": "abundance"},
        ]
        utterance = gen.generate_from_tokens(tokens, grammar="simple")
        assert "forest is dangerous" in utterance
        assert "well has abundance" in utterance

    def test_nl_generator_from_tokens_statement(self):
        gen = SymbolicNLGenerator("test")
        tokens = [{"s": "forest", "p": "is", "o": "dangerous"}]
        utterance = gen.generate_from_tokens(tokens, grammar="statement")
        assert "I know that" in utterance

    def test_composition_type_checked(self):
        gen = CompositionalTokenGenerator(random.Random(42))
        agent = self._make_agent()
        # Try to compose agent + is + agent (invalid: agent -> agent)
        # _type_check_composition should reject it
        result = gen._try_compose(agent, "agent_Test", "is", "agent_Other")
        # agent_Test is AGENT, agent_Other is AGENT, object=AGENT is not STATE
        # so type check should fail
        assert result is None
