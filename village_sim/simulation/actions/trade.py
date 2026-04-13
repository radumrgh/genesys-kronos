from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.coefficients import COEFFICIENTS

CO_SOCIAL = COEFFICIENTS["social"]

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_trade(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    state_before = handler._state_snapshot(agent)
    target_id = decision.target_agent_id
    if not target_id:
        return f"{agent.name:<5} trade       -> failure        | no target"
    
    target = next((a for a in handler.agents if a.agent_id == target_id), None)
    if not target or not target.is_alive:
        return f"{agent.name:<5} trade       -> failure        | target invalid"

    # Level 5 Barter Logic
    food_val = agent.calculate_subjective_value("food")
    wood_val = agent.calculate_subjective_value("wood")
    
    give_resource = "food" if wood_val > food_val else "wood"
    want_resource = "wood" if give_resource == "food" else "food"
    
    if agent.inventory.get(give_resource, 0) < 1:
        give_resource = want_resource
        want_resource = "wood" if give_resource == "food" else "food"
        if agent.inventory.get(give_resource, 0) < 1:
             return f"{agent.name:<5} trade       -> failure        | inventory empty"

    t_give_val = target.calculate_subjective_value(want_resource) 
    t_want_val = target.calculate_subjective_value(give_resource) 
    
    success = False
    trade_summary = ""
    
    target_desperation = max(target.hunger, target.fatigue)
    proposer_greed = CO_SOCIAL.TRADE_GREED_WEALTH_AMBITION if agent.ambition == "wealth" else 1.0
    
    price_multiplier = 1.0
    if target_desperation > CO_SOCIAL.TRADE_DESPERATION_THRESHOLD:
        price_multiplier = CO_SOCIAL.TRADE_PRICE_MULTIPLIER_DESPERATE 
        
    is_tribute = False
    if agent.ambition == "power" and target.trust_of(agent.agent_id) > CO_SOCIAL.TRADE_TRIBUTE_TRUST_THRESHOLD:
        if target.inventory.get(want_resource, 0) > 1:
            is_tribute = True
            price_multiplier = 0.0

    trust_factor = 0.8 + (target.trust_of(agent.agent_id) * 0.4)
    if is_tribute or ((t_want_val * trust_factor) > (t_give_val * proposer_greed * price_multiplier)):
        if is_tribute:
            target.inventory[want_resource] -= 1
            agent.inventory[want_resource] = agent.inventory.get(want_resource, 0) + 1
            trade_summary = f"{agent.name} demanded tribute (1 {want_resource}) from {target.name}."
            target.update_trust(agent.agent_id, CO_SOCIAL.TRADE_TRIBUTE_TRUST_PENALTY)
        else:
            give_amt = 1
            want_amt = round(1 * price_multiplier)
            if want_amt < 1: want_amt = 1
            
            if agent.inventory[give_resource] >= give_amt and target.inventory[want_resource] >= want_amt:
                agent.inventory[give_resource] -= give_amt
                agent.inventory[want_resource] = agent.inventory.get(want_resource, 0) + want_amt
                target.inventory[want_resource] -= want_amt
                target.inventory[give_resource] = target.inventory.get(give_resource, 0) + give_amt
                trade_summary = f"{agent.name} exploited {target.name}: traded {give_amt} {give_resource} for {want_amt} {want_resource}."
                success = True
            else:
                success = False
                trade_summary = f"{agent.name} tried to exploit {target.name}, but inventory was insufficient."
        
        if success or is_tribute:
            agent.update_trust(target_id, CO_SOCIAL.TRADE_SUCCESS_TRUST_BONUS)
            agent.update_emotions(calm_delta=0.05)
            target.update_emotions(calm_delta=0.04)
    else:
        agent.update_resentment(target_id, CO_SOCIAL.TRADE_REJECT_RESENTMENT_BONUS)
        trade_summary = f"{agent.name} proposed an unfair deal to {target.name}, who refused."

    agent.goal = "trade"
    agent.last_action = "trade"
    handler._record_agent_event(
        agent=agent,
        event_type="action_trade",
        location=handler.world.location_key_at(agent.position) or agent.home_key,
        emotional_intensity=0.5 if not is_tribute else 0.8,
        summary=trade_summary,
        decision=decision,
        extra_agents=[target_id],
        metadata_extra={
            "success": success,
            "is_tribute": is_tribute,
            "price_multiplier": price_multiplier,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return (
        f"{agent.name:<5} trade       -> {('success' if (success or is_tribute) else 'failed'):<14} | "
        f"score={decision.score:.2f} | tribute={is_tribute}"
    )
