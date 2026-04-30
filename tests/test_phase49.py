from __future__ import annotations

from village_sim.cognition.narrative_identity import NarrativeSelf


class TestPhase49GoalLocking:
    """Phase 49: Goal Locking / Self-Fulfilling Prophecy."""

    def test_lock_goal_high_ego(self):
        ns = NarrativeSelf()
        ns.identity_traits["ego_strength"] = 0.9
        locked = ns.lock_goal("get_food", tick=1, myth_resonant=True)
        assert locked is True
        assert ns.locked_goal == "get_food"

    def test_lock_goal_low_ego_fails(self):
        ns = NarrativeSelf()
        ns.identity_traits["ego_strength"] = 0.4
        locked = ns.lock_goal("get_food", tick=1)
        assert locked is False
        assert ns.locked_goal is None

    def test_lock_goal_without_myth_needs_higher_ego(self):
        ns = NarrativeSelf()
        ns.identity_traits["ego_strength"] = 0.7
        locked = ns.lock_goal("get_food", tick=1, myth_resonant=False)
        assert locked is False  # threshold is 0.75 without myth
        ns.identity_traits["ego_strength"] = 0.8
        locked = ns.lock_goal("get_food", tick=1, myth_resonant=False)
        assert locked is True

    def test_goal_lock_expires(self):
        ns = NarrativeSelf()
        ns.identity_traits["ego_strength"] = 0.9
        ns.lock_goal("get_food", tick=1)
        assert ns.is_goal_locked(current_tick=10) is True
        assert ns.is_goal_locked(current_tick=60) is False  # expired after 50 ticks
        assert ns.locked_goal is None

    def test_unlock_goal(self):
        ns = NarrativeSelf()
        ns.identity_traits["ego_strength"] = 0.9
        ns.lock_goal("get_food", tick=1)
        assert ns.is_goal_locked(current_tick=5) is True
        ns.unlock_goal()
        assert ns.is_goal_locked(current_tick=5) is False

    def test_goal_lock_ignores_critical_survival(self):
        from village_sim.agents.models import AgentState
        from village_sim.world.models import GridPosition

        agent = AgentState(
            agent_id="test",
            name="Test",
            home_key="home",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
        )
        agent.narrative_self = NarrativeSelf()
        agent.narrative_self.identity_traits["ego_strength"] = 0.9
        agent.narrative_self.lock_goal("explore", tick=1)

        # Set critical survival needs
        agent.hunger = 0.9
        agent.fatigue = 0.9
        agent.energy = 0.05

        # Phase 49: _has_critical_survival_need should return False when locked
        from village_sim.simulation.pipeline import AgentCognitionPhase

        result = AgentCognitionPhase._has_critical_survival_need(agent)
        assert result is False, "Locked goal should ignore survival needs"

    def test_narrative_self_state_dict_includes_lock(self):
        ns = NarrativeSelf()
        ns.identity_traits["ego_strength"] = 0.9
        ns.lock_goal("get_food", tick=10)
        state = ns.state_dict()
        assert state["traits"]["ego_strength"] == 0.9
        assert state["locked_goal"] == "get_food"
        assert state["locked_at_tick"] == 10
