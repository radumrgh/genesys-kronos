from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.norms import observe_for_norms
from village_sim.simulation.actions.result import Failed
from village_sim.memory.models import MemoryEvent
from village_sim.cognition.psychological_aggression import PsychologicalAggressionEngine

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_talk(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    state_before = handler._state_snapshot(agent)
    target_agent_id = decision.target_agent_id
    talk_type = (
        decision.metadata.get("talk_type", "normal") if decision.metadata else "normal"
    )
    if target_agent_id is None:
        from village_sim.cognition import ActionProposal as AP

        return Failed(
            handler._do_move(
                agent,
                AP(
                    action_type="move",
                    reason="looks for someone to talk to",
                    predicted_outcome="should reach a more social area",
                    target_location="well",
                ),
            )
        )

    target = next(
        (other for other in handler.agents if other.agent_id == target_agent_id), None
    )
    if target is None:
        return Failed(f"{agent.name} cannot talk - {target_agent_id} not found")
    mutual_trust = (
        agent.trust_of(target.agent_id) + target.trust_of(agent.agent_id)
    ) / 2

    # Level 6: Anger-driven Social Conflict
    anger_multiplier = 1.0 - (agent.anger * 0.8)  # High anger reduces trust gain

    trust_delta = (0.05 if mutual_trust >= 0.50 else -0.02) * anger_multiplier
    if agent.anger > 0.6:
        trust_delta -= 0.05  # Direct penalty for being furious

    familiarity_delta = 0.06
    resentment_delta = -0.04 if trust_delta > 0 else (0.05 + agent.anger * 0.15)
    attachment_delta = 0.03 if trust_delta > 0 else -0.01

    agent.update_trust(target.agent_id, trust_delta)
    target.update_trust(agent.agent_id, trust_delta)
    agent.update_familiarity(target.agent_id, familiarity_delta)
    target.update_familiarity(agent.agent_id, familiarity_delta)
    agent.update_resentment(target.agent_id, resentment_delta)
    target.update_resentment(agent.agent_id, resentment_delta)

    # Emotional impact
    agent.update_emotions(
        calm_delta=0.05 if trust_delta > 0 else -0.02,
        fear_delta=-0.02 if trust_delta > 0 else 0.03,
        anger_delta=-0.05
        if trust_delta > 0
        else 0.02,  # Talking helps vent if positive
    )
    target.update_emotions(
        calm_delta=0.03 if trust_delta > 0 else -0.01,
        fear_delta=-0.02 if trust_delta > 0 else 0.02,
        anger_delta=0.05 if trust_delta < 0 else -0.02,  # Negative talk spreads anger
    )
    agent.goal = "talk"
    agent.last_action = "talk"

    # Psychological aggression variants
    if talk_type == "gaslight":
        PsychologicalAggressionEngine.attempt_gaslighting(
            agent,
            target,
            belief_engine=getattr(handler, "belief_engine", None),
            tick=handler.world.tick,
        )
    elif talk_type == "bully":
        PsychologicalAggressionEngine.attempt_bullying(
            agent,
            target,
            tick=handler.world.tick,
        )
        # Bullying overrides normal social deltas with negative ones
        trust_delta = -0.10
        target.update_trust(agent.agent_id, trust_delta)
        agent.update_trust(target.agent_id, -0.05)
    elif talk_type == "support":
        PsychologicalAggressionEngine.attempt_support(
            agent,
            target,
            tick=handler.world.tick,
        )
        trust_delta = 0.08
        target.update_trust(agent.agent_id, trust_delta)
        agent.update_trust(target.agent_id, 0.05)

    observe_for_norms(handler, "talk", trust_delta > 0, agent, target)

    # Phase 35: Token-based communication
    tokens_exchanged: list[str] = []
    token_parser = None
    if hasattr(handler, "token_generator") and handler.token_generator is not None:
        from village_sim.cognition.symbolic_nl import TokenParser

        token_parser = TokenParser()

        # Speaker generates grounded tokens
        generated = handler.token_generator.generate_grounded_token(agent)
        if generated:
            tokens_exchanged.append(generated.token)
            # Listener tries to learn the token
            if generated.token not in target.lexicon:
                target.lexicon[generated.token] = generated.components
            # Listener parses token into belief
            if token_parser is not None:
                belief_data = token_parser.infer_belief_from_token(
                    generated.token, target.lexicon, speaker_id=agent.agent_id
                )
                if belief_data and hasattr(handler, "belief_engine"):
                    handler.belief_engine.observe(
                        agent=target,
                        subject=belief_data["subject"],
                        predicate=belief_data["predicate"],
                        object_value=belief_data["object"],
                        confidence=belief_data["confidence"],
                        current_tick=handler.world.tick,
                    )

    if trust_delta > 0:
        handler.belief_engine.observe(
            agent=agent,
            subject=target.agent_id,
            predicate="is",
            object_value="trustworthy",
            confidence=min(0.90, 0.44 + (mutual_trust * 0.35)),
            current_tick=handler.world.tick,
        )
        handler.belief_engine.observe(
            agent=target,
            subject=agent.agent_id,
            predicate="is",
            object_value="trustworthy",
            confidence=min(0.90, 0.42 + (mutual_trust * 0.35)),
            current_tick=handler.world.tick,
        )
    else:
        handler.belief_engine.observe(
            agent=agent,
            subject=target.agent_id,
            predicate="is",
            object_value="untrustworthy",
            confidence=0.46,
            current_tick=handler.world.tick,
        )
        handler.belief_engine.observe(
            agent=target,
            subject=agent.agent_id,
            predicate="is",
            object_value="untrustworthy",
            confidence=0.44,
            current_tick=handler.world.tick,
        )

    # Phase 38: Concept transmission
    concepts_shared: list[str] = []
    if (
        hasattr(handler, "concept_formation_engine")
        and handler.concept_formation_engine
    ):
        for (
            name,
            concept,
        ) in handler.concept_formation_engine.hierarchy.concepts.items():
            if concept.confidence > 0.5 and mutual_trust > 0.4:
                # Share concept with target
                if name not in target.lexicon:
                    target.lexicon[name] = concept.prototype
                concepts_shared.append(name)

    rumors_shared = handler._exchange_rumors(agent, target)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    handler._persist_relationship_pair(agent, target)
    handler._persist_relationship_pair(target, agent)
    handler.memory_store.record_event(
        MemoryEvent(
            tick=handler.world.tick,
            location=current_location,
            agents_involved=[agent.agent_id, target.agent_id],
            event_type="action_talk",
            emotional_intensity=1.0 - mutual_trust,
            summary=f"{agent.name} talks with {target.name} because {decision.reason}.",
            metadata={
                "decision_trace": decision.decision_trace(),
                "predicted_outcome": decision.predicted_outcome,
                **handler._action_outcome_metadata(agent, state_before, decision),
                "social_delta": {
                    "trust_delta": trust_delta,
                    "familiarity_delta": familiarity_delta,
                    "resentment_delta": resentment_delta,
                    "attachment_delta": attachment_delta,
                },
                "rumors_shared": rumors_shared,
                "tokens_exchanged": tokens_exchanged,
                "concepts_shared": concepts_shared,
            },
        )
    )
    handler._update_applied_rules(
        agent=agent,
        decision=decision,
        success=trust_delta > 0,
        failure_context={
            "target_agent_id": target.agent_id,
            "trust_delta": trust_delta,
            "is_night": handler.world.is_night,
        },
    )

    # Level 3: Joint Plans (Cooperation)
    if mutual_trust > 0.72 and handler.rng.random() < 0.25:
        from village_sim.cognition.cooperation import (
            CooperationManager,
            JointGoalProposal,
        )

        goal_name = handler.rng.choice(["shared_gathering", "exploration"])
        proposal = JointGoalProposal(
            proposer_id=agent.agent_id, target_id=target.agent_id, goal_name=goal_name
        )

        if CooperationManager.evaluate_proposal(target, proposal):
            success = CooperationManager.create_joint_plan(agent, target, goal_name)
            if success:
                handler.memory_store.record_history_event(
                    handler.world.tick,
                    "joint_plan_formed",
                    f"{agent.name} and {target.name} agreed on a {goal_name} plan.",
                    0.6,
                )
                return (
                    f"{agent.name:<5} cooperate   -> {target.name:<8} | "
                    f"goal={goal_name} | trust={agent.trust_of(target.agent_id):.2f}"
                )

    token_str = f" tokens={tokens_exchanged}" if tokens_exchanged else ""
    return (
        f"{agent.name:<5} talk        -> {target.name:<8} | "
        f"score={decision.score:.2f} | trust={agent.trust_of(target.agent_id):.2f} familiar={agent.familiarity_of(target.agent_id):.2f}{token_str}"
    )
