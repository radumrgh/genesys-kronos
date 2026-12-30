from __future__ import annotations

from village_sim.cognition.transfer import AgentCognitiveState


# ---------------------------------------------------------------------------
# Phase 19: Transfer Learning v2
# ---------------------------------------------------------------------------


class FakeAgentTransfer:
    def __init__(self):
        self.agent_id = "a1"
        self.genetic_weights = {"hunger": 0.8, "social": 0.3}
        self.beliefs = {}
        self.rules = []
        self.mental_models = {}
        self.strategy_history = []
        self.plan_success_rate = 0.75
        self.inner_monologue = []


class FakeEngine:
    pass


class TestTransferV2:
    def test_extract_evolved_weights(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        assert cs.evolved_weights_snapshot is not None
        assert cs.evolved_weights_snapshot["hunger"] == 0.8

    def test_apply_restores_weights(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        new_agent = FakeAgentTransfer()
        new_agent.genetic_weights = {"hunger": 0.5, "social": 0.5}
        cs.apply_to_agent(new_agent, FakeEngine())
        assert new_agent.genetic_weights["hunger"] == 0.8

    def test_apply_adds_transplant_monologue(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        new_agent = FakeAgentTransfer()
        new_agent.inner_monologue = []
        cs.apply_to_agent(new_agent, FakeEngine())
        assert any("another world" in m for m in new_agent.inner_monologue)

    def test_performance_snapshot(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        assert cs.performance_snapshot["plan_success_rate"] == 0.75
        assert cs.performance_snapshot["age"] == 0
