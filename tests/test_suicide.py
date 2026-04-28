from __future__ import annotations

from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition
from village_sim.cognition.suicide import SuicideEngine
from village_sim.cognition.narrative_identity import NarrativeSelf


class TestSuicide:
    def test_evaluate_intent_narrative_death(self):
        agent = AgentState(
            agent_id="a1",
            name="Agent",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        agent.narrative_self = NarrativeSelf()
        agent.narrative_self.identity_traits["narrative_death"] = 1.0
        intent = SuicideEngine.evaluate_suicidal_intent(agent)
        assert intent == 1.0

    def test_evaluate_intent_crisis(self):
        agent = AgentState(
            agent_id="a1",
            name="Agent",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            despair=0.9,
            grief=0.8,
        )
        agent.narrative_self = NarrativeSelf()
        agent.narrative_self.identity_traits["is_in_crisis"] = 1.0
        agent.narrative_self.identity_traits["ego_strength"] = 0.05
        intent = SuicideEngine.evaluate_suicidal_intent(agent)
        assert intent > 0.0

    def test_enter_ideation(self):
        agent = AgentState(
            agent_id="a1",
            name="Agent",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        SuicideEngine.enter_ideation(agent, tick=10)
        assert agent.suicidal_ideation is True
        assert agent.suicidal_ideation_start_tick == 10
        assert agent.curiosity < 0.5

    def test_tick_ideation_executes(self):
        agent = AgentState(
            agent_id="a1",
            name="Agent",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        SuicideEngine.enter_ideation(agent, tick=1)
        should_execute = SuicideEngine.tick_ideation(agent, tick=10)
        assert should_execute is True

    def test_execute_suicide(self):
        agent = AgentState(
            agent_id="a1",
            name="Agent",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        friend = AgentState(
            agent_id="f1",
            name="Friend",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        friend.attachment[agent.agent_id] = 0.8
        prev_grief = friend.grief
        lines = SuicideEngine.execute_suicide(agent, [agent, friend], tick=1)
        assert not agent.is_alive
        assert friend.grief > prev_grief
        assert any("died by suicide" in line for line in lines)

    def test_intervention_success(self):
        agent = AgentState(
            agent_id="a1",
            name="Agent",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.3,
            gender="male",
            despair=0.6,
        )
        agent.suicidal_ideation = True
        rescuer = AgentState(
            agent_id="r1",
            name="Rescuer",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        rescuer.attachment[agent.agent_id] = 0.8
        success = SuicideEngine.attempt_intervention(rescuer, agent)
        assert success is True
        assert agent.suicidal_ideation is False
        assert agent.despair < 0.6

    def test_intervention_weak_attachment_fails(self):
        agent = AgentState(
            agent_id="a1",
            name="Agent",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            despair=0.9,
        )
        agent.suicidal_ideation = True
        rescuer = AgentState(
            agent_id="r1",
            name="Rescuer",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        rescuer.attachment[agent.agent_id] = 0.2
        success = SuicideEngine.attempt_intervention(rescuer, agent)
        assert success is False
