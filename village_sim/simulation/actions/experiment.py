from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_experiment(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """Handle experiment action - combine items to discover new recipes."""
    state_before = handler._state_snapshot(agent)
    metadata = decision.metadata
    item1 = metadata.get("item1", "wood")
    item2 = metadata.get("item2", "stone")

    if getattr(handler, "experiment_engine", None) is None:
        return f"{agent.name} can't experiment - no engine"

    if not handler.experiment_engine.has_required_inputs((item1, item2), agent):
        return f"{agent.name} can't experiment with {item1}+{item2} - missing inputs"

    tick = handler.world.tick if hasattr(handler, "world") else 0
    exp_result = handler.experiment_engine.attempt_experiment(agent, item1, item2, tick)
    outputs = handler.experiment_engine.apply_experiment_results(agent, exp_result)

    agent.goal = "experiment"
    agent.last_action = "experiment"

    if exp_result.success and exp_result.result:
        output_str = ", ".join(f"{k}={v}" for k, v in outputs.items() if k != "desc")
        agent.update_needs(energy_delta=-0.15)
        agent.planning_depth = min(agent.planning_depth + 1, 3)
        agent.experiences.append(
            {
                "type": "discovery",
                "item": list(outputs.keys())[0] if outputs else "unknown",
                "tick": tick,
            }
        )
        summary = (
            f"{agent.name} experimented with {item1}+{item2} -> {output_str} "
            f"(knowledge +{exp_result.knowledge_gained:.2f})"
        )
        
        # Level 10: Formalized Science - Create Discovery Manuscript
        discovery_title = f"On the properties of {item1} and {item2}"
        manuscript = {
            "id": f"discovery_{tick}_{agent.agent_id[:4]}",
            "type": "manuscript",
            "title": discovery_title,
            "author_id": agent.agent_id,
            "author_name": agent.name,
            "beliefs": [
                {"s": item1, "p": "reacts_with", "o": item2, "c": 1.0},
                {"s": "discovery", "p": "is", "o": output_str.split('=')[0], "c": 0.8}
            ],
            "created_tick": tick
        }
        
        current_location = handler.world.location_key_at(agent.position)
        if current_location == "archive":
            handler.world.shared_manuscripts.append(manuscript)
            summary += " Findings donated to The Great Archive."
        else:
            agent.artifacts.append(manuscript)
            
        success = True
    else:
        agent.update_needs(energy_delta=-0.1)
        summary = f"{agent.name} experiment failed - no discovery"
        success = False

    handler._record_agent_event(
        agent=agent,
        event_type="action_experiment",
        location=handler.world.location_key_at(agent.position) or agent.home_key,
        emotional_intensity=agent.curiosity,
        summary=summary,
        decision=decision,
        metadata_extra={
            "success": success,
            "inputs": [item1, item2],
            "outputs": {
                key: value for key, value in outputs.items() if key != "desc"
            },
            "knowledge_gained": exp_result.knowledge_gained,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary


def handle_craft(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """Handle craft action - create item from known recipe."""
    state_before = handler._state_snapshot(agent)
    recipe_name = decision.metadata.get("recipe") or decision.target_agent_id or "tool"

    if getattr(handler, "experiment_engine", None) is None:
        return f"{agent.name} can't craft - no engine"

    recipes = handler.experiment_engine.get_discovered_recipes()
    recipe = recipes.get(recipe_name)

    if not recipe:
        return f"{agent.name} doesn't know recipe {recipe_name}"

    if not handler.experiment_engine.can_craft(recipe, agent):
        return f"{agent.name} lacks materials for {recipe_name}"

    handler.experiment_engine.consume_inputs(agent, recipe.inputs)
    for output_item, count in recipe.outputs.items():
        agent.inventory[output_item] = agent.inventory.get(output_item, 0) + count

    agent.goal = "craft"
    agent.last_action = "craft"
    agent.update_needs(energy_delta=-0.2)
    summary = f"{agent.name} crafted {recipe_name}: {recipe.description}"
    handler._record_agent_event(
        agent=agent,
        event_type="action_craft",
        location=handler.world.location_key_at(agent.position) or agent.home_key,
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
