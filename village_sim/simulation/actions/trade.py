from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.norms import observe_for_norms
from village_sim.simulation.actions.result import Failed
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
        return Failed(f"{agent.name:<5} trade       -> failure        | no target")
    
    target = next((a for a in handler.agents if a.agent_id == target_id), None)
    if not target or not target.is_alive:
        return Failed(f"{agent.name:<5} trade       -> failure        | target invalid")

    # Preparations for valuation
    agent_beliefs = handler.memory_store.list_beliefs(agent.agent_id)
    agent_known_keys = {(b.subject, b.predicate, b.object) for b in agent_beliefs}
    target_beliefs = handler.memory_store.list_beliefs(target_id)
    target_known_keys = {(b.subject, b.predicate, b.object) for b in target_beliefs}

    # Proposer identifies need
    food_val = agent.calculate_subjective_value("food")
    wood_val = agent.calculate_subjective_value("wood")
    
    success = False
    trade_summary = ""
    
    # 1. Check if target has a book the proposer wants
    wanted_book = None
    if agent.ambition == "knowledge" or agent.curiosity > 0.6:
        for book in target.artifacts:
            if book.get("type") == "manuscript":
                val = agent.calculate_manuscript_value(book, agent_known_keys)
                if val > 6.0: # Significant value threshold
                    wanted_book = book
                    break
    
    # 2. Decide the primary 'Want'
    want_item = None
    if wanted_book:
        want_item = ("artifact", wanted_book)
    else:
        want_res = "food" if food_val > wood_val else "wood"
        if target.inventory.get(want_res, 0) > 0:
            want_item = ("resource", want_res)

    if not want_item:
        return Failed(f"{agent.name:<5} trade       -> failure        | target has nothing wanted")

    # 3. Calculate Target's asking price
    t_greed = CO_SOCIAL.TRADE_GREED_WEALTH_AMBITION if target.ambition == "wealth" else 1.0
    t_desperation = max(target.hunger, target.fatigue)
    t_price_mult = CO_SOCIAL.TRADE_PRICE_MULTIPLIER_DESPERATE if t_desperation > CO_SOCIAL.TRADE_DESPERATION_THRESHOLD else 1.0
    
    if want_item[0] == "resource":
        t_val = target.calculate_subjective_value(want_item[1]) * t_greed * t_price_mult
        asking_price_coins = round(t_val * 5) # Scale to coin values
    else:
        t_val = target.calculate_manuscript_value(want_item[1], target_known_keys) * t_greed
        asking_price_coins = round(t_val)

    # 4. Negotiate Payment
    # Try Coins first
    if agent.inventory.get("coins", 0) >= asking_price_coins and asking_price_coins > 0:
        agent.inventory["coins"] -= asking_price_coins
        target.inventory["coins"] = target.inventory.get("coins", 0) + asking_price_coins
        
        if want_item[0] == "resource":
            target.inventory[want_item[1]] -= 1
            agent.inventory[want_item[1]] = agent.inventory.get(want_item[1], 0) + 1
            trade_summary = f"{agent.name} bought 1 {want_item[1]} from {target.name} for {asking_price_coins} coins."
        else:
            target.artifacts.remove(want_item[1])
            agent.artifacts.append(want_item[1])
            trade_summary = f"{agent.name} purchased '{want_item[1]['title']}' from {target.name} for {asking_price_coins} coins."
        success = True
    else:
        # Fallback to Barter (only for resources)
        if want_item[0] == "resource":
            give_res = "wood" if want_item[1] == "food" else "food"
            if agent.inventory.get(give_res, 0) >= 2: # Barter is expensive (2-for-1)
                t_give_val = target.calculate_subjective_value(give_res)
                if (t_give_val * 2) > (t_val * 0.9): # Target accepts barter
                    agent.inventory[give_res] -= 2
                    target.inventory[give_res] = target.inventory.get(give_res, 0) + 2
                    target.inventory[want_item[1]] -= 1
                    agent.inventory[want_item[1]] = agent.inventory.get(want_item[1], 0) + 1
                    trade_summary = f"{agent.name} bartered: 2 {give_res} for 1 {want_item[1]} from {target.name}."
                    success = True
                else:
                    trade_summary = f"{agent.name} tried to barter with {target.name}, but the value was too low."
            else:
                trade_summary = f"{agent.name} couldn't afford {want_item[1]} from {target.name} (needs {asking_price_coins} coins)."
        else:
            trade_summary = f"{agent.name} couldn't afford '{want_item[1]['title']}' (needs {asking_price_coins} coins)."

    # Social Feedback
    if success:
        agent.update_trust(target_id, CO_SOCIAL.TRADE_SUCCESS_TRUST_BONUS)
        observe_for_norms(handler, "trade", True, agent, target)
        agent.update_emotions(calm_delta=0.05, joy_delta=0.05)
    else:
        agent.update_resentment(target_id, CO_SOCIAL.TRADE_REJECT_RESENTMENT_BONUS)

    agent.goal = "trade"
    agent.last_action = "trade"
    handler._record_agent_event(
        agent=agent,
        event_type="action_trade",
        location=handler.world.location_key_at(agent.position) or agent.home_key,
        emotional_intensity=0.5,
        summary=trade_summary,
        decision=decision,
        extra_agents=[target_id],
        metadata_extra={
            "success": success,
            "want_type": want_item[0],
            "price_coins": asking_price_coins if success else 0,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    handler._update_applied_rules(
        agent=agent,
        decision=decision,
        success=success,
        failure_context={
            "target_agent_id": target_id,
            "want_type": want_item[0],
            "is_night": handler.world.is_night,
        },
    )
    line = f"economy     -> {agent.name:<8} | {trade_summary}"
    return line if success else Failed(line)
