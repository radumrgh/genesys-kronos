from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_craft(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    """Agent crafts a tool or item (Level 10)."""
    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    
    # Check if a specific recipe was requested
    recipe_name = decision.metadata.get("recipe") or decision.target_agent_id
    if recipe_name and recipe_name != "tool" and getattr(handler, "experiment_engine", None):
        recipes = handler.experiment_engine.get_discovered_recipes()
        recipe = recipes.get(recipe_name)
        if recipe:
            if not handler.experiment_engine.can_craft(recipe, agent):
                return Failed(f"{agent.name:<5} craft       -> failure        | lacks materials for {recipe_name}")
            
            handler.experiment_engine.consume_inputs(agent, recipe.inputs)
            for output_item, count in recipe.outputs.items():
                agent.inventory[output_item] = agent.inventory.get(output_item, 0) + count
            
            agent.goal = "craft"
            agent.last_action = "craft"
            agent.update_needs(energy_delta=-0.2)
            summary = f"industry    -> {agent.name:<8} | crafted {recipe_name}: {recipe.description}"
            handler._record_agent_event(
                agent=agent,
                event_type="action_craft",
                location=current_location,
                emotional_intensity=0.4,
                summary=summary,
                decision=decision,
                metadata_extra={
                    "recipe": recipe_name,
                    "inputs": list(recipe.inputs),
                    "outputs": dict(recipe.outputs),
                    **handler._action_outcome_metadata(agent, state_before, decision),
                },
            )
            return summary

    # Default to tool crafting
    # Costs
    wood_cost = 5
    # Since stone might not be in inventory, we assume they need at least wood
    if agent.inventory.get("wood", 0) < wood_cost:
        return Failed(f"{agent.name:<5} craft       -> failure        | not enough wood")
    
    # Tool Types
    tool_types = [
        {"name": "Sharp Axe", "bonus": "wood", "multiplier": 1.5},
        {"name": "Sturdy Hoe", "bonus": "food", "multiplier": 1.5},
        {"name": "Cart", "bonus": "speed", "multiplier": 1.2}
    ]
    
    selected_tool = handler.rng.choice(tool_types)
    tool_id = f"tool_{handler.world.tick}_{agent.agent_id[:4]}"
    
    artifact = {
        "id": tool_id,
        "type": "tool",
        "name": selected_tool["name"],
        "bonus_type": selected_tool["bonus"],
        "bonus_value": selected_tool["multiplier"],
        "created_tick": handler.world.tick
    }
    
    # Execution
    agent.inventory["wood"] -= wood_cost
    agent.artifacts.append(artifact)
    agent.update_needs(fatigue_delta=0.20, energy_delta=-0.15)
    agent.update_emotions(joy_delta=0.15, curiosity_delta=0.10)
    
    agent.goal = "craft"
    agent.last_action = "craft"
    
    summary = f"industry    -> {agent.name:<8} | crafted a {artifact['name']}."
    
    handler._record_agent_event(
        agent=agent,
        event_type="action_craft",
        location=current_location,
        emotional_intensity=0.7,
        summary=summary,
        decision=decision,
        metadata_extra={
            "tool_name": artifact["name"],
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary
