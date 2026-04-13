from __future__ import annotations
import pytest


def test_get_food_plan(mock_engine):
    """Verify that a hungry agent without food plans a move -> gather -> eat sequence (multi-hop)."""
    agent = mock_engine.agents[0]

    agent.inventory = {"food": 0}
    agent.hunger = 0.8
    agent.goal_stack = []

    mock_engine.step()

    assert len(agent.goal_stack) > 0, "Plan should be created"
    root = agent.goal_stack[0]
    assert root.name == "survive"

    get_food = next((g for g in root.subgoals if g.name == "get_food"), None)
    assert get_food is not None, "get_food goal should exist"

    subgoals = [g.name for g in get_food.subgoals]
    assert "op_move" in subgoals, "get_food should have op_move"

    # Multi-hop: siblings should include op_gather and op_eat
    assert "op_gather" in subgoals, "Multi-hop chain has gather (as sibling)"
    assert "op_eat" in subgoals, "Multi-hop chain has eat (as sibling)"

    assert agent.last_action == "move"


def test_htn_hunger_interrupt(mock_engine):
    """Verify that extreme hunger interrupts an active social or exploration plan."""
    from village_sim.cognition.planner import Goal

    agent = mock_engine.agents[0]

    # Setup: agent is in the middle of a fake "explore" plan
    agent.goal_stack = [Goal(name="explore", status="active")]
    agent.hunger = 0.95  # Critical threshold crossed

    mock_engine.step()

    # The planner should have dumped "explore" and forced "survive"
    assert len(agent.goal_stack) > 0
    root = agent.goal_stack[0]
    assert root.name == "survive", (
        "Agent should have dropped explore for survive due to extreme hunger"
    )
