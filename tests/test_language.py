import random

import pytest

from village_sim.agents.models import AgentState
from village_sim.cognition.language import (
    CompositionalTokenGenerator,
    HypothesisTokenBuilder,
    GeneratedToken,
)
from village_sim.world.models import GridPosition


@pytest.fixture
def rng():
    return random.Random(42)


@pytest.fixture
def agent():
    return AgentState(
        agent_id="test_agent",
        name="TestAgent",
        home_key="house_1",
        role="balanced",
        position=GridPosition(x=10, y=10),
        energy=0.8,
        hunger=0.3,
        fatigue=0.2,
        fear=0.1,
        curiosity=0.8,
        calm=0.6,
    )


class TestCompositionalTokenGenerator:
    def test_generate_semantic_token(self, agent, rng):
        generator = CompositionalTokenGenerator(rng)

        token = generator.generate_token(
            agent, "field", "is", "dangerous", force_new=True
        )

        assert token is not None
        assert token.token.startswith("tok-")
        assert token.origin in ["composed", "composed_pred", "generated"]
        assert token.confidence > 0

    def test_compose_from_atomics(self, agent, rng):
        agent.lexicon["tok-food"] = {"s": "food"}
        agent.lexicon["tok-dangerous"] = {"o": "dangerous"}

        generator = CompositionalTokenGenerator(rng)

        token = generator.generate_token(agent, "food", "is", "dangerous")

        assert token is not None

    def test_semantic_abbrev(self, agent, rng):
        generator = CompositionalTokenGenerator(rng)

        assert generator._semantic_abbrev("dangerous") == "dng"
        assert generator._semantic_abbrev("field") == "fld"
        assert generator._semantic_abbrev("ab") == "abx"

    def test_extract_atomic_tokens(self, agent, rng):
        agent.lexicon["tok-food"] = {"s": "food"}
        agent.lexicon["tok-dangerous"] = {"o": "dangerous"}
        agent.lexicon["tok-field-is-dangerous"] = {
            "s": "field",
            "p": "is",
            "o": "dangerous",
        }

        generator = CompositionalTokenGenerator(rng)

        atoms = generator.extract_atomic_tokens(agent)

        assert len(atoms["subjects"]) == 1
        assert len(atoms["objects"]) == 1

    def test_count_composable_pairs(self, agent, rng):
        agent.lexicon["tok-food"] = {"s": "food"}
        agent.lexicon["tok-wood"] = {"s": "wood"}
        agent.lexicon["tok-dangerous"] = {"o": "dangerous"}
        agent.lexicon["tok-safe"] = {"o": "safe"}

        generator = CompositionalTokenGenerator(rng)

        pairs = generator.count_composable_pairs(agent)

        assert pairs == 4


class TestHypothesisTokenBuilder:
    def test_build_correlation_token(self, agent, rng):
        builder = HypothesisTokenBuilder(rng)

        token = builder.build_correlation_token(agent, "action_eat", "action_rest", 0.8)

        assert token is not None

    def test_low_correlation_no_token(self, agent, rng):
        builder = HypothesisTokenBuilder(rng)

        token = builder.build_correlation_token(agent, "action_eat", "action_rest", 0.3)

        assert token is None
