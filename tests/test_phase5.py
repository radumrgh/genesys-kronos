from __future__ import annotations

import pytest

from village_sim.cognition.goal_generation import (
    GoalGeneratorManager,
    IntrinsicGoal,
    OpenEndedGoalGenerator,
)
from village_sim.cognition.self_modification import SelfModifier
from village_sim.cognition.transfer import AgentCognitiveState, MultiWorldTransfer


# ---------------------------------------------------------------------------
# Open-Ended Goal Generation
# ---------------------------------------------------------------------------


class MockAgentGoal:
    def __init__(self):
        self.agent_id = "a1"
        self.hunger = 0.5
        self.fatigue = 0.3
        self.energy = 0.7
        self.health = 1.0
        self.attachment = {"a2": 0.6}
        self.discovered_macros = []
        self.plan_success_rate = 0.6
        self.efficiency_history = [0.5] * 20
        self.beliefs = {}
        self.mental_models = {}


class MockEvent:
    def __init__(self, event_type):
        self.event_type = event_type


class MockSensoryField:
    def flatten(self):
        return [0.1] * 100


class TestOpenEndedGoalGenerator:
    def test_no_goals_when_boring(self):
        gen = OpenEndedGoalGenerator("a1")
        agent = MockAgentGoal()
        agent.attachment = {}  # no social motivation
        agent.discovered_macros = []  # no competence motivation

        class EmptyNet:
            def get_reputation(self, aid):
                return 0.0

            def get_community(self, aid):
                return None

            def detect_communities(self):
                return {}

        goals = gen.generate_goals(
            agent,
            tick=10,
            recent_events=[],
            sensory_field=None,
            social_network=EmptyNet(),
        )
        assert len(goals) == 0

    def test_information_gain_goal(self):
        gen = OpenEndedGoalGenerator("a1")
        agent = MockAgentGoal()
        events = [MockEvent(f"event_{i}") for i in range(10)]
        sensory = MockSensoryField()
        goals = gen.generate_goals(
            agent,
            tick=10,
            recent_events=events,
            sensory_field=sensory,
            social_network=None,
        )
        info_goals = [g for g in goals if g.motivation_type == "information_gain"]
        assert len(info_goals) > 0

    def test_competence_goal(self):
        gen = OpenEndedGoalGenerator("a1")
        agent = MockAgentGoal()
        agent.discovered_macros = [{"name": "macro1"}, {"name": "macro2"}]
        goals = gen.generate_goals(
            agent, tick=10, recent_events=[], sensory_field=None, social_network=None
        )
        comp_goals = [g for g in goals if g.motivation_type == "competence"]
        assert len(comp_goals) > 0

    def test_social_goal(self):
        gen = OpenEndedGoalGenerator("a1")
        agent = MockAgentGoal()
        agent.attachment = {"a2": 0.8, "a3": 0.7}

        class FakeNet:
            def get_reputation(self, aid):
                return 0.3

            def get_community(self, aid):
                return 0

            def detect_communities(self):
                return {"a1": 0, "a2": 0, "a3": 1}

        goals = gen.generate_goals(
            agent,
            tick=10,
            recent_events=[],
            sensory_field=None,
            social_network=FakeNet(),
        )
        social_goals = [g for g in goals if g.motivation_type == "social"]
        assert len(social_goals) > 0

    def test_goal_timeout_clears_old(self):
        gen = OpenEndedGoalGenerator("a1")
        gen.active_goals = [
            IntrinsicGoal(name="old", motivation_type="test", created_at=0)
        ]
        agent = MockAgentGoal()
        gen.generate_goals(
            agent, tick=300, recent_events=[], sensory_field=None, social_network=None
        )
        assert all(g.name != "old" for g in gen.active_goals)

    def test_select_action_from_goal(self):
        gen = OpenEndedGoalGenerator("a1")
        gen.active_goals = [
            IntrinsicGoal(
                name="g1", motivation_type="test", priority=0.8, target="investigate"
            )
        ]
        action = gen.select_action_from_goal(MockAgentGoal())
        assert action == "investigate"

    def test_state_dict_roundtrip(self):
        gen = OpenEndedGoalGenerator("a1")
        gen.active_goals = [IntrinsicGoal(name="g1", motivation_type="test")]
        state = gen.state_dict()
        gen2 = OpenEndedGoalGenerator("a1")
        gen2.load_state_dict(state)
        assert len(gen2.active_goals) == 1


class TestGoalGeneratorManager:
    def test_lifecycle(self):
        mgr = GoalGeneratorManager()
        g1 = mgr.get_or_create("a1")
        g2 = mgr.get_or_create("a1")
        assert g1 is g2


# ---------------------------------------------------------------------------
# Self-Modification
# ---------------------------------------------------------------------------


class MockAgentMod:
    def __init__(self):
        self.agent_id = "a1"
        self.age = 150
        self.hunger = 0.5
        self.fatigue = 0.3
        self.energy = 0.7
        self.health = 1.0
        self.genetic_weights = {
            "hunger": 1.0,
            "fatigue": 1.0,
            "fear": 1.0,
            "curiosity": 1.0,
            "social": 1.0,
            "altruism": 1.0,
            "calm": 1.0,
        }
        self.plan_success_rate = 0.3
        self.efficiency_history = [0.3] * 20
        self.experiences = [
            {"action": "gather", "outcome": "failure"} for _ in range(10)
        ]
        self.is_alive = True


class TestSelfModifier:
    def test_adjust_cognitive_weights_low_success(self):
        agent = MockAgentMod()
        adj = SelfModifier.adjust_cognitive_weights(agent)
        assert adj is not None
        assert agent.genetic_weights["curiosity"] > 1.0
        assert agent.genetic_weights["fear"] < 1.0

    def test_propose_rule_change_eligible(self):
        agent = MockAgentMod()
        prop = SelfModifier.propose_rule_change(agent, world_tick=100)
        assert prop is not None
        assert prop["type"] == "proposed_rule"
        # Phase 34: action may be the failing action or an alternative
        assert prop["action"] in {"gather", "craft"}

    def test_propose_rule_change_too_young(self):
        agent = MockAgentMod()
        agent.age = 10
        prop = SelfModifier.propose_rule_change(agent, world_tick=100)
        assert prop is None

    def test_vote_on_proposals(self):
        agent = MockAgentMod()
        agent.experiences = [
            {"action": "gather", "outcome": "failure"} for _ in range(5)
        ]
        proposals = [
            {"action": "gather", "proposal": "restrict_gather"},
        ]
        passed = SelfModifier.vote_on_proposals(proposals, [agent])
        assert len(passed) == 1
        assert passed[0]["status"] == "passed"


# ---------------------------------------------------------------------------
# Transfer
# ---------------------------------------------------------------------------


class MockEngineTransfer:
    def __init__(self):
        self.forward_model_manager = type(
            "M",
            (),
            {
                "get": lambda self, aid: None,
                "get_or_create": lambda self, aid: type(
                    "FM",
                    (),
                    {"state_dict": lambda: {}, "load_state_dict": lambda s: None},
                )(),
            },
        )()
        self.mbrl_manager = type("M", (), {"get": lambda self, aid: None})()
        self.deep_meta_manager = type(
            "M",
            (),
            {
                "get": lambda self, aid: None,
                "get_or_create": lambda self, aid: type(
                    "ML",
                    (),
                    {"state_dict": lambda: {}, "load_state_dict": lambda s: None},
                )(),
            },
        )()
        self.neural_causal_manager = type(
            "M",
            (),
            {
                "get": lambda self, aid: None,
                "get_or_create": lambda self, aid: type(
                    "NC",
                    (),
                    {"state_dict": lambda: {}, "load_state_dict": lambda s: None},
                )(),
            },
        )()
        self.action_invention = type(
            "M",
            (),
            {
                "get": lambda self, aid: None,
                "get_or_create": lambda self, aid: type(
                    "AI",
                    (),
                    {"state_dict": lambda: {}, "load_state_dict": lambda s: None},
                )(),
            },
        )()


class MockAgentTransfer:
    def __init__(self):
        self.agent_id = "a1"
        self.beliefs = {
            ("forest", "is", "dangerous"): type(
                "B",
                (),
                {
                    "subject": "forest",
                    "predicate": "is",
                    "object": "dangerous",
                    "confidence": 0.8,
                },
            )(),
        }
        self.rules = []
        self.mental_models = {"a2": {"trust": 0.5}}


class TestAgentCognitiveState:
    def test_from_agent(self):
        agent = MockAgentTransfer()
        engine = MockEngineTransfer()
        cs = AgentCognitiveState.from_agent(agent, engine)
        assert cs.agent_id == "a1"
        assert len(cs.beliefs_snapshot) == 1

    def test_apply_to_agent(self):
        agent = MockAgentTransfer()
        agent.beliefs = {}
        agent.mental_models = {}
        engine = MockEngineTransfer()
        cs = AgentCognitiveState("a1")
        cs.beliefs_snapshot = [
            {
                "subject": "field",
                "predicate": "has",
                "object": "abundance",
                "confidence": 0.7,
            }
        ]
        cs.mental_models_snapshot = {"a3": {"trust": 0.9}}
        cs.apply_to_agent(agent, engine)
        assert len(agent.beliefs) == 1
        assert "a3" in agent.mental_models
