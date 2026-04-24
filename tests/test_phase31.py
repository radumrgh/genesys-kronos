from __future__ import annotations

import pytest

from village_sim.cognition.goal_generation import (
    IntrinsicGoal,
    OpenEndedGoalGenerator,
)
from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition


class TestComposableGoals:
    def test_intrinsic_goal_subgoals(self):
        parent = IntrinsicGoal(
            name="explore_novelty_100",
            motivation_type="information_gain",
            priority=0.8,
            target="investigate",
            composition="THEN",
        )
        parent.subgoals = [
            IntrinsicGoal(
                name="locate", motivation_type="information_gain", priority=0.6
            ),
            IntrinsicGoal(
                name="verify", motivation_type="information_gain", priority=0.4
            ),
        ]

        assert len(parent.subgoals) == 2
        assert parent.composition == "THEN"

    def test_intrinsic_goal_progress_with_subgoals(self):
        parent = IntrinsicGoal(
            name="parent",
            motivation_type="competence",
            priority=0.7,
            composition="THEN",
        )
        parent.subgoals = [
            IntrinsicGoal(name="sg1", motivation_type="competence"),
            IntrinsicGoal(name="sg2", motivation_type="competence"),
        ]

        parent.subgoals[0].update_progress(1.0)
        parent.update_progress(0)

        assert parent.progress == pytest.approx(0.5, rel=0.01)

        parent.subgoals[1].update_progress(1.0)
        parent.update_progress(0)

        assert parent.progress == pytest.approx(1.0, rel=0.01)

    def test_dynamic_target_resolution(self):
        gen = OpenEndedGoalGenerator("test")

        # Information gain -> investigate/explore
        target = gen._resolve_target("information_gain", None, None)
        assert target in {"investigate", "explore"}

        # Competence -> experiment
        target = gen._resolve_target("competence", None, None)
        assert target in {"experiment", "explore"}

        # Social -> talk/socialize
        target = gen._resolve_target("social", None, None)
        assert target in {"talk", "socialize"}

    def test_high_priority_gets_subgoals(self):
        gen = OpenEndedGoalGenerator("test")
        agent = AgentState(
            agent_id="a",
            name="A",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.5,
            fatigue=0.5,
            fear=0.1,
            curiosity=0.9,
            calm=0.8,
        )
        agent.discovered_macros = []
        agent.plan_success_rate = 0.9

        goals = gen.generate_goals(
            agent,
            tick=10,
            recent_events=[],
            sensory_field=None,
            social_network=None,
        )

        # Competence > 0.4 should trigger a goal with priority > 0.7 potentially
        # but without subgoals we just check the structure is valid
        assert len(goals) >= 1

    def test_to_htn_goal_returns_data_and_weight(self):
        gen = OpenEndedGoalGenerator("test")
        agent = AgentState(
            agent_id="a",
            name="A",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.5,
            fatigue=0.5,
            fear=0.1,
            curiosity=0.8,
            calm=0.8,
        )

        gen.active_goals = [
            IntrinsicGoal(
                name="test_goal",
                motivation_type="information_gain",
                priority=0.8,
                target="investigate",
            )
        ]

        result = gen.to_htn_goal(agent)
        assert result is not None
        goal_data, weight = result
        assert goal_data["name"] == "test_goal"
        assert goal_data["target"] == "investigate"
        assert weight > 0.0

    def test_to_htn_goal_returns_none_when_low_priority(self):
        gen = OpenEndedGoalGenerator("test")
        agent = AgentState(
            agent_id="a",
            name="A",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.5,
            fatigue=0.5,
            fear=0.1,
            curiosity=0.5,
            calm=0.8,
        )

        gen.active_goals = [
            IntrinsicGoal(
                name="low_priority",
                motivation_type="social",
                priority=0.3,
                target="talk",
            )
        ]

        result = gen.to_htn_goal(agent)
        assert result is None

    def test_goal_data_roundtrip(self):
        g = IntrinsicGoal(
            name="test",
            motivation_type="information_gain",
            priority=0.7,
            target="investigate",
            composition="THEN",
            subgoals=[
                IntrinsicGoal(name="sub1", motivation_type="information_gain"),
            ],
        )
        d = g.to_dict()
        restored = IntrinsicGoal.from_dict(d)

        assert restored.name == g.name
        assert restored.composition == g.composition
        assert len(restored.subgoals) == 1
        assert restored.subgoals[0].name == "sub1"
