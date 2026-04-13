from __future__ import annotations
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.simulation.action_handler import ActionHandler

class EvolutionEngine:
    """Level 5: Handles self-directed modification of genetic weights and needs.
    
    Allows agents to 'evolve' their utility function based on life experience and success.
    """
    
    @staticmethod
    def reflect_and_evolve(agent: AgentState, handler: ActionHandler, rng: random.Random) -> str | None:
        """Periodic self-modification step."""
        if handler.world.tick % 50 != 0:
            return None
            
        success = agent.plan_success_rate
        weights = agent.genetic_weights
        
        # Determine the 'biological' pressure
        mutation_summary = None
        
        # Mutation rate depends on stress/failure
        mutation_rate = 0.08 if success > 0.8 else 0.18
        
        # Choose a random weight to 're-engineer'
        trait = rng.choice(list(weights.keys()))
        old_val = weights[trait]
        
        # Decision logic for evolution
        if success < 0.65:
            # FAILURE DRIVE: Increase survival traits
            if trait in {"hunger", "fatigue", "fear"}:
                 weights[trait] = min(2.5, weights[trait] + mutation_rate)
            else:
                 weights[trait] = max(0.2, weights[trait] - mutation_rate)
            mutation_summary = f"{agent.name} evolved survival trait '{trait}' (focusing on needs due to failures)."
        
        elif success > 0.85:
            # SUCCESS DRIVE: Can afford exploration or socialization
            if trait in {"curiosity", "social", "altruism"}:
                 weights[trait] = min(2.0, weights[trait] + mutation_rate)
            else:
                 # Optimize: slightly lower hunger awareness if very successful
                 weights[trait] = max(0.5, weights[trait] - (mutation_rate * 0.5))
            mutation_summary = f"{agent.name} evolved higher-order trait '{trait}' (optimizing for prosperity)."
            
        else:
            # STABILITY: Small drift
            drift = rng.uniform(-0.03, 0.03)
            weights[trait] = max(0.1, min(3.0, weights[trait] + drift))
            # No summary for minor drifts to avoid log spam
            
        if mutation_summary:
            handler.memory_store.record_history_event(
                handler.world.tick, "agent_evolution",
                f"{mutation_summary} (old: {old_val:.2f}, new: {weights[trait]:.2f})",
                0.4
            )
            return mutation_summary
            
        return None
