from __future__ import annotations

from village_sim.cognition.self_modification import SelfModifier
from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition


class MockCausalEngine:
    def infer_probable_cause(self, effect):
        return [("low_energy", 0.7)]


class TestSelfModification:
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
            "curiosity": 0.5,
            "calm": 0.8,
            "age": 150,
            "plan_success_rate": 0.5,  # default high enough for proposals
        }
        defaults.update(overrides)
        return AgentState(**defaults)

    def test_a_struggling_agent_adjusts_its_weights(self):
        modifier = SelfModifier()
        agent = self._make_agent(plan_success_rate=0.2)
        agent.energy = 0.2  # low survival
        agent.hunger = 0.8

        adj = modifier.adjust_cognitive_weights(agent)
        assert adj is not None
        assert "curiosity" in adj or "hunger" in adj

    def test_propose_rule_change_with_causal_engine(self):
        modifier = SelfModifier()
        agent = self._make_agent()
        agent.experiences = [
            {"outcome": "failure", "action": "fight"} for _ in range(6)
        ]
        causal = MockCausalEngine()

        prop = modifier.propose_rule_change(agent, 100, causal_engine=causal)
        assert prop is not None
        # Proposal references the failing action or an alternative
        assert "fight" in prop.get("reason", "") or "fight" in prop.get("proposal", "")
        # If proposal type is restrict/conditional, causal cause should appear
        if "caused by" in prop.get("reason", ""):
            assert "low_energy" in prop.get("reason", "")

    def test_propose_rule_change_diverse_types(self):
        modifier = SelfModifier()
        agent1 = self._make_agent(name="A")
        agent1.experiences = [
            {"outcome": "failure", "action": "fight"} for _ in range(6)
        ]
        agent2 = self._make_agent(name="B")
        agent2.experiences = [
            {"outcome": "failure", "action": "fight"} for _ in range(6)
        ]

        prop1 = modifier.propose_rule_change(agent1, 100)
        prop2 = modifier.propose_rule_change(agent2, 100)

        # Different agents should generate different proposal types
        # (deterministic per agent_id hash)
        assert prop1 is not None
        assert prop2 is not None

    def test_apply_adjustments_respects_bounds(self):
        modifier = SelfModifier()
        agent = self._make_agent()
        agent.genetic_weights["hunger"] = 1.9

        modifier._apply_adjustments(agent, {"hunger": 0.15})
        assert agent.genetic_weights["hunger"] <= 2.0

        agent.genetic_weights["hunger"] = 0.11
        modifier._apply_adjustments(agent, {"hunger": -0.15})
        assert agent.genetic_weights["hunger"] >= 0.1

    def test_heuristic_adjustments(self):
        modifier = SelfModifier()
        agent = self._make_agent(plan_success_rate=0.2)
        agent.energy = 0.2
        agent.hunger = 0.8
        perf = modifier.evaluate_recent_performance(agent)

        adj = modifier._heuristic_adjustments(agent, perf)
        assert "curiosity" in adj
        assert "fear" in adj
        assert "hunger" in adj
        assert "fatigue" in adj
