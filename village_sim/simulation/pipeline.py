from __future__ import annotations
from typing import TYPE_CHECKING, List
import random

from village_sim.cognition import ActionProposal

if TYPE_CHECKING:
    from village_sim.simulation.engine import SimulationEngine
    from village_sim.agents.models import AgentState
    from village_sim.cognition.meta_learning import ContextOutcome


class SimulationPhase:
    def run(self, engine: SimulationEngine) -> List[str]:
        raise NotImplementedError


class WorldEventPhase(SimulationPhase):
    def run(self, engine: SimulationEngine) -> List[str]:
        generated_events = engine.event_orchestrator.generate(
            engine.world, engine.agents, engine.memory_store
        )
        return engine._apply_world_events(generated_events)


class PoliticalPhase(SimulationPhase):
    def run(self, engine: SimulationEngine) -> List[str]:
        lines = []
        if engine.world.tick % 100 == 0:
            lines.extend(engine._elect_leader())
        return lines


class SocialSystemsPhase(SimulationPhase):
    def run(self, engine: SimulationEngine) -> List[str]:
        lines = []
        # Level 4: Social Norms
        if engine.world.tick % 20 == 0:
            engine.norms_engine.update_norms()
            if engine.norms_engine.active_norms:
                engine.memory_store.record_history_event(
                    engine.world.tick,
                    "norm_update",
                    f"Active norms: {', '.join(list(engine.norms_engine.active_norms)[:3])}",
                    0.4,
                )

        # Level 5: Source Intelligence Audit
        if engine.world.tick % 5 == 0:
            engine._audit_all_sources()

        # Social Spark
        engine._force_social_interactions()
        return lines


class AgentCognitionPhase(SimulationPhase):
    PLAN_RULE_VETO_THRESHOLD = -0.12
    REACTIVE_RULE_OVERRIDE_THRESHOLD = 0.10
    REACTIVE_RULE_OVERRIDE_SCORE = 0.85

    def run(self, engine: SimulationEngine) -> List[str]:
        lines = []
        for agent in engine.agents:
            if not agent.is_alive:
                continue

            # 1. Biology & Drift
            previous_alive = agent.is_alive
            agent.apply_passive_drift(engine.world.is_night)
            if not agent.is_alive and previous_alive:
                lines.append(
                    f"death       -> {agent.name:<8} | passed away due to age or health"
                )
                from village_sim.memory import MemoryEvent

                engine.memory_store.record_event(
                    MemoryEvent(
                        tick=engine.world.tick,
                        location=engine.world.location_key_at(agent.position)
                        or agent.home_key,
                        agents_involved=[agent.agent_id],
                        event_type="agent_death",
                        emotional_intensity=1.0,
                        summary=f"{agent.name} has passed away.",
                        metadata={"age": agent.age, "cause": "biological_failure"},
                    )
                )
                from village_sim.simulation.coefficients import COEFFICIENTS

                for other in engine.agents:
                    if other.is_alive and other.agent_id != agent.agent_id:
                        if other.attachment_of(agent.agent_id) > 0.7:
                            other.update_emotions(
                                grief_delta=COEFFICIENTS["emotional"].GRIEF_ON_DEATH,
                                despair_delta=0.4,
                            )
                            other.experiences.append(
                                {
                                    "type": "death",
                                    "name": agent.name,
                                    "tick": engine.world.tick,
                                    "cause": "biological_failure",
                                }
                            )
                continue

            # 2. Belief Decay
            engine.belief_engine.decay_agent_beliefs(agent, engine.world.tick)

            # 3. Social Modeling
            nearby_agents = engine.agent_grid.query_radius(agent.position, radius=2)
            for other in nearby_agents:
                if other.agent_id == agent.agent_id:
                    continue
                recent_social_events = engine.memory_store.recent_events_for_agent(
                    other.agent_id, limit=3
                )
                from village_sim.cognition.tom import TheoryOfMind

                TheoryOfMind.update_mental_model(
                    agent, other.agent_id, recent_social_events
                )

            # 4. Meta-Cognition & Strategy
            if engine.world.tick % 5 == 0:
                from village_sim.cognition.strategy import StrategyManager

                pivot_log = StrategyManager.evaluate_strategy(agent, engine.rng)
                if pivot_log:
                    lines.append(f"strategy    -> {agent.name:<8} | pivot: {pivot_log}")

            # 5. Reputation
            if engine.world.tick % 10 == 0:
                from village_sim.agents.reputation import ReputationManager

                ReputationManager.update_agent_reputation_view(
                    agent, engine.memory_store
                )

            # 6. Planning & Action
            context = engine._build_context(agent)
            planned_action_data = engine.planner.get_next_action(agent, engine.agents)

            previous_goal = agent.goal
            if planned_action_data:
                metadata = planned_action_data.get("metadata", {})
                planned_decision = ActionProposal(
                    action_type=planned_action_data["action_type"],
                    reason=metadata.get(
                        "reason",
                        f"part of plan: {agent.goal_stack[-1].name if agent.goal_stack else 'unknown'}",
                    ),
                    predicted_outcome="planning outcome",
                    target_location=metadata.get("target"),
                    target_agent_id=metadata.get("target_agent_id"),
                    metadata={
                        **dict(metadata),
                        "decision_source": "planner",
                    },
                )
                engine.decision_engine.score_proposal(agent, context, planned_decision)
                decision = planned_decision

                reactive_decision = engine.decision_engine.choose_action(agent, context)
                reactive_decision.metadata.setdefault(
                    "decision_source", "reactive_override"
                )
                reactive_decision.metadata["overrode_planner_action"] = (
                    planned_decision.action_type
                )

                if planned_decision.rule_modifier <= self.PLAN_RULE_VETO_THRESHOLD:
                    reactive_decision.metadata["override_reason"] = (
                        "rule veto on planned action"
                    )
                    decision = reactive_decision
                elif (
                    reactive_decision.rule_modifier
                    >= self.REACTIVE_RULE_OVERRIDE_THRESHOLD
                    and reactive_decision.score >= self.REACTIVE_RULE_OVERRIDE_SCORE
                    and reactive_decision.action_type != planned_decision.action_type
                ):
                    reactive_decision.metadata["override_reason"] = (
                        "reactive rule-backed option outscored the plan"
                    )
                    reactive_decision.metadata.setdefault(
                        "planner_reason", planned_decision.reason
                    )
                    decision = reactive_decision
            else:
                decision = engine.decision_engine.choose_action(agent, context)
                decision.metadata.setdefault("decision_source", "reactive")

            action_line = engine.action_handler.execute(agent, decision)
            lines.append(action_line)

            # Goal Sync for UI
            if agent.goal_stack:
                agent.goal = agent.goal_stack[-1].name

            engine.action_handler._record_goal_change(agent, previous_goal, decision)

            # 7. Evolution
            from village_sim.cognition.evolution import EvolutionEngine

            evolution_log = EvolutionEngine.reflect_and_evolve(
                agent, engine.action_handler, engine.rng
            )
            if evolution_log:
                lines.append(f"evolve      -> {agent.name:<8} | {evolution_log}")

            # 8. Level 8: Proto-AGI Engines (Meta-Learning & Curiosity)
            if hasattr(engine, "meta_learning_engine") and hasattr(
                engine, "curiosity_engine"
            ):
                from village_sim.cognition.meta_learning import ContextOutcome

                # Track outcome for meta-learning
                outcome = ContextOutcome(
                    tick=engine.world.tick,
                    action_type=agent.last_action,
                    success_score=1.0 if agent.last_action != "death" else 0.0,
                    primary_need_before=agent.hunger,
                    energy_before=agent.energy,
                    location=engine.world.location_key_at(agent.position) or "unknown",
                )
                weight_adj = (
                    engine.meta_learning_engine.compute_inverse_weight_adjustment(
                        agent, outcome
                    )
                )
                if weight_adj:
                    engine.meta_learning_engine.apply_weight_gradients(
                        agent, weight_adj, learning_rate=0.05
                    )

                # Curiosity-driven hypothesis testing
                if agent.curiosity > 0.5 and engine.world.tick % 10 == 0:
                    hypothesis = engine.curiosity_engine.form_hypothesis(
                        agent, f"observed {agent.last_action}", "location", "is", "safe"
                    )
                    if hypothesis:
                        possible_actions = [
                            {"action_type": "explore"},
                            {"action_type": "investigate"},
                            {"action_type": "gather"},
                        ]
                        test_action = engine.curiosity_engine.choose_test_action(
                            agent, hypothesis, possible_actions
                        )
                        if test_action:
                            decision = ActionProposal(
                                action_type=test_action.action_type,
                                reason=f"curiosity test: {hypothesis.statement}",
                                predicted_outcome=test_action.expected_outcome,
                            )
                            action_line = engine.action_handler.execute(agent, decision)
                            lines.append(
                                f"curiosity   -> {agent.name:<8} | testing: {hypothesis.statement}"
                            )

            # 9. Level 11: Advanced Cognition (Causal, Counterfactual, etc.)
            if hasattr(engine, "attention_engine"):
                salience = engine.attention_engine.compute_salience(agent, engine.world)
                engine.attention_engine.update_attention_focus(agent, salience)

            if hasattr(engine, "working_memory_engine"):
                engine.working_memory_engine.clear_expired_tasks(
                    agent, engine.world.tick
                )

            if hasattr(engine, "causal_engine"):
                if agent.last_action and agent.last_action != "spawned":
                    effect = f"result_{agent.last_action}"
                    engine.causal_engine.observe(agent.last_action, effect)
                    causal_explanation = engine.causal_engine.explain_event(effect)
                    if causal_explanation and engine.world.tick % 50 == 0:
                        agent.inner_monologue.append(causal_explanation)

            if hasattr(engine, "counterfactual_engine"):
                if agent.last_action and agent.last_action != "spawned":
                    outcome = "success" if agent.energy > 0.3 else "failure"
                    engine.counterfactual_engine.record_outcome(
                        agent.last_action, outcome
                    )

            if hasattr(engine, "self_monitoring_engine"):
                if agent.last_action and agent.last_action != "spawned":
                    success = agent.energy > 0.2
                    expected = len(agent.goal_stack) > 0
                    engine.self_monitoring_engine.record_action_result(
                        agent, agent.last_action, success, expected
                    )
                    commentary = engine.self_monitoring_engine.generate_self_commentary(
                        agent
                    )
                    if commentary:
                        agent.inner_monologue.append(commentary)

        return lines


class BiologicalPhase(SimulationPhase):
    def run(self, engine: SimulationEngine) -> List[str]:
        return []


class ReflectionPhase(SimulationPhase):
    def run(self, engine: SimulationEngine) -> List[str]:
        lines = []
        if (
            engine.config.enable_reflection
            and engine.world.tick % engine.config.reflection_interval == 0
        ):
            lines.extend(engine._run_reflections())
        return lines
