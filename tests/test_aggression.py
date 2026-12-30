from __future__ import annotations

import random

from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition
from village_sim.simulation.actions.attack import handle_attack
from village_sim.cognition.utility import UtilityDecisionEngine, DecisionContext
from village_sim.config import SimulationConfig


class MockActionHandler:
    def __init__(self, agents):
        self.agents = agents
        self.agent_grid = MockGrid(agents)
        self.world = MockWorld()
        self.emergent_norms_engine = None
        self.rng = random.Random(42)
        self.population = self

    def kill(self, agent, cause, killer=None):
        agent.is_alive = False

    def _record_agent_event(self, **kwargs):
        pass

    def _update_applied_rules(self, agent, decision, success):
        pass


class MockGrid:
    def __init__(self, agents):
        self._agents = agents

    def query_radius(self, position, radius):
        return [a for a in self._agents if a.is_alive]


class MockWorld:
    def __init__(self):
        self.tick = 1

    def location_key_at(self, position):
        return "field"


class TestPhysicalAggression:
    def test_attack_deals_damage(self):
        attacker = AgentState(
            agent_id="a1",
            name="Attacker",
            home_key="h",
            role="guard",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            anger=0.8,
            combat_skill=0.3,
            violence_tendency=0.5,
        )
        target = AgentState(
            agent_id="t1",
            name="Target",
            home_key="h",
            role="farmer",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            health=0.2,
        )
        handler = MockActionHandler([attacker, target])
        from village_sim.cognition import ActionProposal

        decision = ActionProposal(
            action_type="attack",
            reason="rage",
            predicted_outcome="harm",
            target_agent_id="t1",
        )
        result = handle_attack(handler, attacker, decision)
        assert target.health < 0.2 or not target.is_alive
        assert attacker.energy < 0.8
        assert attacker.calm < 0.5
        assert "Target" in result

    def test_attack_kills_and_tracks_wins(self):
        attacker = AgentState(
            agent_id="a1",
            name="Attacker",
            home_key="h",
            role="guard",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            anger=1.0,
            combat_skill=0.5,
            violence_tendency=0.8,
        )
        target = AgentState(
            agent_id="t1",
            name="Target",
            home_key="h",
            role="farmer",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            health=0.05,
        )
        handler = MockActionHandler([attacker, target])
        from village_sim.cognition import ActionProposal

        decision = ActionProposal(
            action_type="attack",
            reason="rage",
            predicted_outcome="harm",
            target_agent_id="t1",
        )
        result = handle_attack(handler, attacker, decision)
        assert not target.is_alive
        assert attacker.combat_wins == 1
        assert target.combat_losses == 1
        assert "killed" in result

    def test_attack_no_target(self):
        attacker = AgentState(
            agent_id="a1",
            name="Attacker",
            home_key="h",
            role="guard",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        handler = MockActionHandler([attacker])
        from village_sim.cognition import ActionProposal

        decision = ActionProposal(
            action_type="attack",
            reason="rage",
            predicted_outcome="harm",
            target_agent_id=None,
        )
        result = handle_attack(handler, attacker, decision)
        assert "failed" in result

    def test_attack_option_utility(self):
        engine = UtilityDecisionEngine()
        config = SimulationConfig()
        attacker = AgentState(
            agent_id="a1",
            name="Attacker",
            home_key="h",
            role="guard",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            anger=0.8,
            violence_tendency=0.6,
        )
        target = AgentState(
            agent_id="t1",
            name="Target",
            home_key="h",
            role="farmer",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        attacker.resentment[target.agent_id] = 0.8
        context = DecisionContext(
            config=config,
            world=MockWorld(),
            current_location="field",
            nearby_agents=[target],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={},
            rules=[],
        )
        proposal = engine._attack_option(attacker, context)
        assert proposal is not None
        assert proposal.action_type == "attack"
        assert proposal.target_agent_id == target.agent_id

    def test_attack_option_suppressed_when_calm(self):
        engine = UtilityDecisionEngine()
        config = SimulationConfig()
        attacker = AgentState(
            agent_id="a1",
            name="Attacker",
            home_key="h",
            role="guard",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            anger=0.2,
            violence_tendency=0.1,
        )
        target = AgentState(
            agent_id="t1",
            name="Target",
            home_key="h",
            role="farmer",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        context = DecisionContext(
            config=config,
            world=MockWorld(),
            current_location="field",
            nearby_agents=[target],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={},
            rules=[],
        )
        proposal = engine._attack_option(attacker, context)
        assert proposal is None
