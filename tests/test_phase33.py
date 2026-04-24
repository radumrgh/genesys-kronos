from __future__ import annotations

import pytest

from village_sim.cognition.self_monitoring import SelfMonitoringEngine
from village_sim.agents.models import AgentState, Goal
from village_sim.world.models import GridPosition


class MockBelief:
    """Minimal stand-in for BeliefRecord."""

    def __init__(self, subject, predicate, object, confidence=0.8):
        self.subject = subject
        self.predicate = predicate
        self.object = object
        self.confidence = confidence


class TestBeliefConditionedMonologue:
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
        }
        defaults.update(overrides)
        return AgentState(**defaults)

    def _seed_history(self, engine: SelfMonitoringEngine, agent: AgentState):
        """Add enough history for commentary generation."""
        for i in range(5):
            engine.record_action_result(
                agent, "move", success=True, expected_success=True
            )

    def test_need_state_narrative_critical_hunger(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent(hunger=0.85)
        self._seed_history(engine, agent)

        commentary = engine.generate_self_commentary(agent)
        assert commentary is not None
        assert "hunger is critical" in commentary.lower()

    def test_need_state_narrative_exhaustion(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent(fatigue=0.85)
        self._seed_history(engine, agent)

        commentary = engine.generate_self_commentary(agent)
        assert commentary is not None
        assert "exhausted" in commentary.lower()

    def test_belief_narrative_high_confidence(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent()
        self._seed_history(engine, agent)
        beliefs = [MockBelief("forest", "is", "dangerous", confidence=0.9)]

        commentary = engine.generate_self_commentary(
            agent, beliefs=beliefs, goal_stack=[], mental_models={}
        )
        assert commentary is not None
        assert "believe" in commentary.lower()
        assert "forest" in commentary.lower()

    def test_belief_narrative_low_confidence(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent()
        self._seed_history(engine, agent)
        beliefs = [MockBelief("well", "has", "scarcity", confidence=0.5)]

        commentary = engine.generate_self_commentary(
            agent, beliefs=beliefs, goal_stack=[], mental_models={}
        )
        assert commentary is not None
        assert "suspect" in commentary.lower()

    def test_goal_narrative(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent()
        agent.goal = "get_food"
        self._seed_history(engine, agent)

        goal_stack = [Goal(name="get_food", priority=1.0)]
        commentary = engine.generate_self_commentary(
            agent, beliefs=[], goal_stack=goal_stack, mental_models={}
        )
        assert commentary is not None
        assert "trying to" in commentary.lower() or "working on" in commentary.lower()

    def test_social_narrative_trust(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent()
        agent.attachment = {"Alice": 0.8}
        self._seed_history(engine, agent)

        commentary = engine.generate_self_commentary(
            agent, beliefs=[], goal_stack=[], mental_models={}
        )
        assert commentary is not None
        assert "Alice" in commentary

    def test_temporal_narrative_declining(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent()
        for i in range(5):
            engine.record_action_result(
                agent, "move", success=False, expected_success=True
            )

        commentary = engine.generate_self_commentary(
            agent, beliefs=[], goal_stack=[], mental_models={}
        )
        assert commentary is not None
        assert "getting worse" in commentary.lower()

    def test_temporal_narrative_improving(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent()
        for i in range(5):
            engine.record_action_result(
                agent, "move", success=True, expected_success=True
            )

        commentary = engine.generate_self_commentary(
            agent, beliefs=[], goal_stack=[], mental_models={}
        )
        assert commentary is not None
        assert "improving" in commentary.lower()

    def test_fallback_hardcoded_when_no_context(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent()
        for i in range(5):
            engine.record_action_result(
                agent, "move", success=False, expected_success=True
            )

        # No beliefs/goal_stack/mental_models passed — still generates
        # belief-conditioned commentary from agent state and history
        commentary = engine.generate_self_commentary(agent)
        assert commentary is not None
        # Temporal narrative should detect declining performance
        assert "worse" in commentary.lower() or "unpredictable" in commentary.lower()

    def test_multiple_parts_combined(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent(hunger=0.7, fatigue=0.3)
        agent.attachment = {"Bob": 0.75}
        for i in range(5):
            engine.record_action_result(
                agent, "move", success=True, expected_success=True
            )
        beliefs = [MockBelief("field", "is", "safe", confidence=0.8)]
        goal_stack = [Goal(name="explore", priority=0.8)]

        commentary = engine.generate_self_commentary(
            agent, beliefs=beliefs, goal_stack=goal_stack, mental_models={}
        )
        assert commentary is not None
        # Should contain at least 2 parts combined
        assert len(commentary.split(".")) >= 2

    def test_insufficient_history_returns_none(self):
        engine = SelfMonitoringEngine()
        agent = self._make_agent()
        # Only 2 entries, need >= 3
        engine.record_action_result(agent, "move", success=True, expected_success=True)
        engine.record_action_result(agent, "move", success=True, expected_success=True)

        commentary = engine.generate_self_commentary(agent)
        assert commentary is None
