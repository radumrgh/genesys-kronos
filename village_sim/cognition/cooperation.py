from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from village_sim.agents.models import SURVIVAL_GOALS, Goal

if TYPE_CHECKING:
    from village_sim.agents import AgentState

# agreed goal -> what each party does, how much it matters, where
JOINT_GOALS = {
    "shared_gathering": ("gather", 0.8, "field"),
    "exploration": ("investigate", 0.7, "forest"),
}


@dataclass
class JointGoalProposal:
    proposer_id: str
    target_id: str
    goal_name: str
    metadata: dict[str, Any] = field(default_factory=dict)
    accepted: bool = False

class CooperationManager:
    """Level 3 B.4: Handles explicit cooperation and joint plans."""
    
    @staticmethod
    def evaluate_proposal(agent: AgentState, proposal: JointGoalProposal) -> bool:
        # Simple heuristic: Accept if trust is high or hunger is desperate and goal leads to food
        trust = agent.trust_of(proposal.proposer_id)
        if trust > 0.65:
            return True
        
        if proposal.goal_name == "provide_food" and agent.hunger > 0.6:
            return True
            
        return False

    @staticmethod
    def create_joint_plan(proposer: AgentState, target: AgentState, goal_name: str) -> bool:
        """Both drop their pastime for the shared goal, if both are free to."""
        if goal_name not in JOINT_GOALS or not (_is_free(proposer) and _is_free(target)):
            return False
        name, priority, place = JOINT_GOALS[goal_name]
        for agent in (proposer, target):
            goal = Goal(
                name=name, priority=priority, metadata={"target": place, "joint": True}
            )
            root = agent.goal_stack[0] if agent.goal_stack else Goal(name="survive")
            root.add_subgoal(goal)
            agent.goal_stack = [root, goal]
        return True


def _is_free(agent: AgentState) -> bool:
    """True unless the agent sees to a survival need or already has an agreement."""
    if len(agent.goal_stack) < 2:
        return True
    pursued = agent.goal_stack[1]
    return pursued.name not in SURVIVAL_GOALS and not pursued.metadata.get("joint")
