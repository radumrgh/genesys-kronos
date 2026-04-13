from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.world import WorldState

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
        """Adds complementary goals to both agents' stacks."""
        from village_sim.agents.models import Goal
        
        if goal_name == "shared_gathering":
            # Proposer goes to tavern (social hub) after gathering
            proposer.goal_stack.append(Goal(name="gather", priority=0.8, metadata={"target": "field"}))
            # Target follows and helps
            target.goal_stack.append(Goal(name="gather", priority=0.8, metadata={"target": "field"}))
            return True
        
        if goal_name == "exploration":
            proposer.goal_stack.append(Goal(name="investigate", priority=0.7, metadata={"target": "forest"}))
            target.goal_stack.append(Goal(name="investigate", priority=0.7, metadata={"target": "forest"}))
            return True
            
        return False
