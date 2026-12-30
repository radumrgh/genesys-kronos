from __future__ import annotations
from typing import TYPE_CHECKING, Optional
from village_sim.agents.models import Goal
from village_sim.cognition import manuscripts
from village_sim.cognition.utility import DecisionContext

if TYPE_CHECKING:
    from village_sim.cognition.planning.planner import HTNPlanner
    from village_sim.agents.models import AgentState


def decompose_seek_knowledge(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    context: DecisionContext | None = None,
) -> Optional[dict]:
    known = context.beliefs if context is not None else {}
    if manuscripts.unread(agent.artifacts, known):
        goal.add_subgoal(
            planner._goal_step("op_read", goal.depth + 1, "Reading the book in hand")
        )
        return None

    planner._add_sibling_goals(
        goal,
        planner._goal_step(
            "op_move",
            goal.depth + 1,
            "Hop 1: Go to the Great Archive",
            metadata={"target": "archive"},
        ),
        planner._goal_step("study", goal.depth + 1, "Hop 2: Study there"),
    )
    return None


def decompose_study(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    context: DecisionContext | None = None,
) -> Optional[dict]:
    """At the archive: read what is new, else add what is missing."""
    known = context.beliefs if context is not None else {}
    archive = planner.world.shared_manuscripts
    if manuscripts.unread(archive, known):
        step, why = "op_read", "Reading from the archive"
    elif manuscripts.unpublished(agent) or (
        manuscripts.can_afford_writing(agent)
        and manuscripts.news_for(archive, known.values())
    ):
        step, why = "op_write", "Adding to the archive"
    else:
        return None  # nothing to learn or tell: the visit was in vain
    goal.add_subgoal(planner._goal_step(step, goal.depth + 1, why))
    return None
