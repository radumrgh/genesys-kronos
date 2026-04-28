from __future__ import annotations

from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition
from village_sim.cognition.corruption import CorruptionEngine
from village_sim.cognition.narrative_identity import NarrativeSelf


class TestCorruption:
    def test_corruption_opportunity_high(self):
        elder = AgentState(
            agent_id="e1",
            name="Elder",
            home_key="h",
            role="elder",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            corruption_tendency=0.8,
        )
        elder.narrative_self = NarrativeSelf()
        elder.narrative_self.identity_traits["ego_strength"] = 0.9
        opp = CorruptionEngine.evaluate_corruption_opportunity(elder)
        assert opp > CorruptionEngine.CORRUPTION_THRESHOLD

    def test_corruption_opportunity_low_with_norms(self):
        elder = AgentState(
            agent_id="e1",
            name="Elder",
            home_key="h",
            role="elder",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            corruption_tendency=0.8,
        )
        elder.internalized_norms = {"honesty", "fair_distribution"}
        elder.narrative_self = NarrativeSelf()
        elder.narrative_self.identity_traits["ego_strength"] = 0.9
        opp = CorruptionEngine.evaluate_corruption_opportunity(elder)
        assert opp < CorruptionEngine.CORRUPTION_THRESHOLD

    def test_favoritism_weights(self):
        elder = AgentState(
            agent_id="e1",
            name="Elder",
            home_key="h",
            role="elder",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            corruption_tendency=0.8,
        )
        elder.narrative_self = NarrativeSelf()
        elder.narrative_self.identity_traits["ego_strength"] = 0.9
        family = AgentState(
            agent_id="c1",
            name="Elder Jr",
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
        outsider = AgentState(
            agent_id="c2",
            name="Outsider",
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
        elder.attachment[family.agent_id] = 0.8
        weights = CorruptionEngine.apply_favoritism(elder, [family, outsider])
        assert weights[family.agent_id] > weights[outsider.agent_id]

    def test_no_favoritism_when_honest(self):
        elder = AgentState(
            agent_id="e1",
            name="Elder",
            home_key="h",
            role="elder",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            corruption_tendency=0.1,
        )
        c1 = AgentState(
            agent_id="c1",
            name="C1",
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
        weights = CorruptionEngine.apply_favoritism(elder, [c1])
        assert weights[c1.agent_id] == 1.0

    def test_extortion(self):
        guard = AgentState(
            agent_id="g1",
            name="Guard",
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
            corruption_tendency=0.8,
        )
        guard.narrative_self = NarrativeSelf()
        guard.narrative_self.identity_traits["ego_strength"] = 0.9
        guard.resentment["c1"] = 0.8
        citizen = AgentState(
            agent_id="c1",
            name="Citizen",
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
        prev_fear = citizen.fear
        success = CorruptionEngine.attempt_extortion(guard, citizen, tick=1)
        assert success is True
        assert citizen.fear > prev_fear
        assert citizen.resentment[guard.agent_id] > 0.0

    def test_fraud_detection(self):
        author = AgentState(
            agent_id="a1",
            name="Scholar",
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
            corruption_tendency=0.8,
        )
        author.narrative_self = NarrativeSelf()
        author.narrative_self.identity_traits["ego_strength"] = 0.9
        manuscript = {
            "beliefs": [
                {"c": 0.99},
                {"c": 0.98},
            ]
        }
        detected = CorruptionEngine.detect_fraud_in_manuscript(manuscript, author)
        assert detected is True

    def test_audit_finds_favoritism(self):
        elder = AgentState(
            agent_id="e1",
            name="Elder",
            home_key="h",
            role="elder",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        c1 = AgentState(
            agent_id="c1",
            name="C1",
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
        c2 = AgentState(
            agent_id="c2",
            name="C2",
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
        distributions = {"c1": 8, "c2": 2}
        suspicious = CorruptionEngine.audit_welfare_distribution(
            elder, distributions, [c1, c2]
        )
        assert "c1" in suspicious

    def test_reputation_penalty(self):
        corrupt = AgentState(
            agent_id="c1",
            name="Corrupt",
            home_key="h",
            role="elder",
            position=GridPosition(0, 0),
            energy=0.8,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        observer = AgentState(
            agent_id="o1",
            name="Observer",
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
        observer.trust[corrupt.agent_id] = 0.7
        CorruptionEngine.apply_reputation_penalty(corrupt, [observer])
        assert observer.trust[corrupt.agent_id] < 0.7
        assert observer.resentment[corrupt.agent_id] > 0.0
