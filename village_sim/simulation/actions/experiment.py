from __future__ import annotations

from village_sim.agents import AgentState
from village_sim.cognition import ActionProposal
from village_sim.simulation.action_handler import ActionHandler


def handle_experiment(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """Handle experiment action - combine items to discover new recipes."""
    metadata = getattr(decision, "metadata", {})
    item1 = metadata.get("item1", "wood")
    item2 = metadata.get("item2", "stone")

    if not hasattr(handler, "experiment_engine"):
        return f"{agent.name} can't experiment - no engine"

    tick = handler.world.tick if hasattr(handler, "world") else 0
    exp_result = handler.experiment_engine.attempt_experiment(agent, item1, item2, tick)

    if exp_result.success and exp_result.result:
        outputs = handler.experiment_engine.apply_experiment_results(agent, exp_result)
        output_str = ", ".join(f"{k}={v}" for k, v in outputs.items() if k != "desc")
        agent.energy -= 0.15
        agent.planning_depth = min(agent.planning_depth + 1, 3)
        agent.experiences.append(
            {
                "type": "discovery",
                "item": list(outputs.keys())[0] if outputs else "unknown",
                "tick": tick,
            }
        )
        return (
            f"{agent.name} experimented with {item1}+{item2} -> {output_str} "
            f"(knowledge +{exp_result.knowledge_gained:.2f})"
        )
    else:
        agent.energy -= 0.1
        return f"{agent.name} experiment failed - no discovery"


def handle_craft(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """Handle craft action - create item from known recipe."""
    recipe_name = getattr(decision, "target_agent_id", "tool")

    if not hasattr(handler, "experiment_engine"):
        return f"{agent.name} can't craft - no engine"

    recipes = handler.experiment_engine.get_discovered_recipes()
    recipe = recipes.get(recipe_name)

    if not recipe:
        return f"{agent.name} doesn't know recipe {recipe_name}"

    if not handler.experiment_engine.can_craft(recipe, agent):
        return f"{agent.name} lacks materials for {recipe_name}"

    for output_item, count in recipe.outputs.items():
        agent.inventory[output_item] = agent.inventory.get(output_item, 0) + count

    for input_item in recipe.inputs:
        if input_item in agent.inventory:
            agent.inventory[input_item] -= 1
            if agent.inventory[input_item] <= 0:
                del agent.inventory[input_item]

    agent.energy -= 0.2
    return f"{agent.name} crafted {recipe_name}: {recipe.description}"
