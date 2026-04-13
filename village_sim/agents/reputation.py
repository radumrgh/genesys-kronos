from __future__ import annotations
from typing import TYPE_CHECKING
import statistics

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState
    from village_sim.memory.store import MemoryStore

class ReputationManager:
    """Manages the public reputation system of the village. (Level 4)"""
    
    @staticmethod
    def calculate_reputation(agent_id: str, memory_store: MemoryStore) -> float:
        """Calculates an agent's public reputation based on shared experiences."""
        # Reputation is the average trust other agents have in this agent
        all_relationships = memory_store.connection.execute(
            "SELECT trust FROM relationships WHERE target_id = ?", (agent_id,)
        ).fetchall()
        
        if not all_relationships:
            return 0.5
            
        trust_scores = [row["trust"] for row in all_relationships]
        return statistics.mean(trust_scores)

    @staticmethod
    def update_agent_reputation_view(agent: AgentState, memory_store: MemoryStore):
        """Updates the agent's internal cache of others' reputations."""
        # For Level 4, we'll store this in the agent's mental models
        for other_id in agent.trust:
             rep = ReputationManager.calculate_reputation(other_id, memory_store)
             mm = agent.mental_models.setdefault(other_id, {})
             mm["public_reputation"] = rep
