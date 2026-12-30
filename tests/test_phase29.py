from __future__ import annotations

from unittest.mock import MagicMock

from village_sim.cognition.planner import HTNPlanner
from village_sim.cognition.cultural_evolution import EmergentNormsEngine, EmergentNorm
from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition


class MockWorld:
    def __init__(self):
        self.tick = 1
        self.is_night = False
        self.width = 20
        self.height = 20

    def location_key_at(self, pos):
        return "field"


class TestNormEnforcement:
    def _make_agent(self, name="Test") -> AgentState:
        return AgentState(
            agent_id=f"agent_{name}",
            name=name,
            home_key="house",
            role="balanced",
            position=GridPosition(1, 1),
            energy=0.5,
            hunger=0.5,
            fatigue=0.5,
            fear=0.1,
            curiosity=0.5,
            calm=0.8,
        )

    def test_norm_compliance_bias_from_internalized_norms(self):
        world = MockWorld()
        norms_engine = MagicMock()
        norms_engine.get_norm_compliance_bonus = MagicMock(return_value=0.0)
        emergent = EmergentNormsEngine()

        planner = HTNPlanner(
            world,
            norms_engine=norms_engine,
            emergent_norms_engine=emergent,
        )

        agent = self._make_agent()
        agent.internalized_norms = {"Do talk for positive outcomes"}

        from village_sim.cognition import ActionProposal

        proposal = ActionProposal(
            action_type="talk",
            reason="test",
            predicted_outcome="test",
        )
        bias = planner._norm_compliance_bias(agent, proposal)

        # Internalized norms should give a bonus for prosocial actions
        assert bias > 0.0

    def test_norm_compliance_bias_from_emergent_norms(self):
        world = MockWorld()
        emergent = EmergentNormsEngine()
        # Fake a crystallized norm
        norm = EmergentNorm(
            "Do talk for positive outcomes", observed_count=5, action="talk"
        )
        norm.violation_count = 1
        emergent.crystallized_norms["talk"] = norm

        planner = HTNPlanner(
            world,
            emergent_norms_engine=emergent,
        )

        agent = self._make_agent()
        from village_sim.cognition import ActionProposal

        proposal = ActionProposal(
            action_type="talk",
            reason="test",
            predicted_outcome="test",
        )
        bias = planner._norm_compliance_bias(agent, proposal)

        # Norm strength = 5/6 ≈ 0.83, bias = 0.08 * 0.83 ≈ 0.066
        assert bias > 0.0

    def test_agent_state_has_norm_fields(self):
        agent = self._make_agent()
        assert hasattr(agent, "norm_violations")
        assert hasattr(agent, "internalized_norms")
        assert isinstance(agent.norm_violations, list)
        assert isinstance(agent.internalized_norms, set)
