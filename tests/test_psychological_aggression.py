from __future__ import annotations

from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition
from village_sim.cognition.psychological_aggression import PsychologicalAggressionEngine
from village_sim.cognition.narrative_identity import NarrativeSelf


class TestPsychologicalAggression:
    def test_vulnerability_low_ego(self):
        target = AgentState(
            agent_id="t1",
            name="Target",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.2,
            gender="female",
        )
        target.narrative_self = NarrativeSelf()
        target.narrative_self.identity_traits["ego_strength"] = 0.1
        target.trust["a1"] = 0.2
        vuln = PsychologicalAggressionEngine.compute_vulnerability(target)
        assert vuln > 0.5

    def test_vulnerability_high_ego(self):
        target = AgentState(
            agent_id="t1",
            name="Target",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.8,
            gender="female",
        )
        target.narrative_self = NarrativeSelf()
        target.narrative_self.identity_traits["ego_strength"] = 0.9
        target.trust["a1"] = 0.8
        vuln = PsychologicalAggressionEngine.compute_vulnerability(target)
        assert vuln < 0.5

    def test_bully_motivation(self):
        agent = AgentState(
            agent_id="a1",
            name="Bully",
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
            anger=0.9,
            violence_tendency=0.8,
        )
        agent.narrative_self = NarrativeSelf()
        agent.narrative_self.identity_traits["ego_strength"] = 0.9
        agent.resentment["t1"] = 0.8
        motivation = PsychologicalAggressionEngine.compute_bully_motivation(agent)
        assert motivation > 0.5

    def test_bullying_damages_ego(self):
        bully = AgentState(
            agent_id="a1",
            name="Bully",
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
        target = AgentState(
            agent_id="t1",
            name="Target",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="female",
        )
        target.narrative_self = NarrativeSelf()
        prev_despair = target.despair
        PsychologicalAggressionEngine.attempt_bullying(bully, target, tick=1)
        assert target.despair > prev_despair
        assert any(e.event_type == "bullying" for e in target.narrative_self.events)

    def test_repeated_bullying_detected(self):
        target = AgentState(
            agent_id="t1",
            name="Target",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="female",
        )
        target.narrative_self = NarrativeSelf()
        for i in range(4):
            target.narrative_self.add_event(
                tick=i,
                event_type="bullying",
                interpretation="a1 mocked me",
                emotional_valence=-0.6,
            )
        assert PsychologicalAggressionEngine.is_repeated_bullying(target, "a1")

    def test_support_heals(self):
        supporter = AgentState(
            agent_id="a1",
            name="Helper",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        target = AgentState(
            agent_id="t1",
            name="Target",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="female",
            despair=0.8,
        )
        target.narrative_self = NarrativeSelf()
        PsychologicalAggressionEngine.attempt_support(supporter, target, tick=1)
        assert target.despair < 0.8
        assert any(e.event_type == "support" for e in target.narrative_self.events)

    def test_narrative_inverse_bias_for_bullying(self):
        ns = NarrativeSelf()
        ns.identity_traits["ego_strength"] = 0.1
        ns.add_event(
            tick=1,
            event_type="bullying",
            interpretation="mocked",
            emotional_valence=-0.5,
        )
        # Low ego victim internalizes bullying: valence should be more negative
        event = ns.events[-1]
        assert event.emotional_valence < -0.5

    def test_narrative_normal_bias_for_non_bullying(self):
        ns = NarrativeSelf()
        ns.identity_traits["ego_strength"] = 0.9
        ns.add_event(
            tick=1,
            event_type="failure",
            interpretation="failed",
            emotional_valence=-0.5,
        )
        # High ego dampens normal negative events
        event = ns.events[-1]
        assert event.emotional_valence > -0.5
