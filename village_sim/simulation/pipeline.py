from __future__ import annotations
from typing import TYPE_CHECKING, List
import random

from village_sim.agents.reputation import ReputationManager
from village_sim.cognition.evolution import EvolutionEngine
from village_sim.cognition.meta_learning import ContextOutcome
from village_sim.cognition.strategy import StrategyManager
from village_sim.cognition.tom import TheoryOfMind
from village_sim.cognition import ActionProposal
from village_sim.memory import MemoryEvent
from village_sim.simulation.coefficients import COEFFICIENTS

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
    LOCAL_SIGNAL_INTENSITY_THRESHOLD = 0.55
    LOCAL_SIGNAL_OVERRIDE_SCORE = 0.55
    CRITICAL_OVERRIDE_HUNGER = 0.82
    CRITICAL_OVERRIDE_FATIGUE = 0.88
    CRITICAL_OVERRIDE_ENERGY = 0.12
    SAFETY_INFERENCE_CONFIDENCE = 0.12
    SAFETY_INFERENCE_MIN_FEAR = 0.25
    SAFETY_INFERENCE_SAFE_CAP = 0.55
    SAFETY_INFERENCE_DANGER_CAP = 0.35
    SAFETY_INFERENCE_CALM_BOOST = 0.02
    SAFETY_INFERENCE_FEAR_REDUCTION = -0.02
    GOAL_ALIASES = {
        "eat": "get_food",
        "gather": "get_food",
        "trade": "get_food",
        "talk": "socialize",
        "read": "seek_knowledge",
        "write": "seek_knowledge",
        "reproduce": "compound_form_family",
    }

    @classmethod
    def _normalize_goal_label(cls, goal_name: str | None) -> str:
        if not goal_name:
            return "stabilize"
        normalized = goal_name[3:] if goal_name.startswith("op_") else goal_name
        return cls.GOAL_ALIASES.get(normalized, normalized)

    @classmethod
    def _semantic_goal_name(cls, goal_stack, fallback: str | None = None) -> str:
        for goal in reversed(goal_stack):
            if goal.name == "survive" or goal.name.startswith("op_"):
                continue
            return cls._normalize_goal_label(goal.name)
        if goal_stack:
            return cls._normalize_goal_label(goal_stack[-1].name)
        return cls._normalize_goal_label(fallback)

    @classmethod
    def _build_curiosity_probe(cls, engine, agent, context):
        current_location = context.current_location
        if current_location is None:
            return None, []

        local_stimuli = [
            stimulus
            for stimulus in context.nearby_stimuli
            if stimulus.location_key == current_location
        ]
        if local_stimuli:
            strongest = max(local_stimuli, key=lambda stimulus: stimulus.intensity)
            hypothesis = engine.curiosity_engine.form_hypothesis(
                agent,
                f"observed {strongest.event_type}",
                current_location,
                "is",
                "dangerous",
            )
            return hypothesis, [
                {
                    "action_type": "investigate",
                    "target": current_location,
                    "viable": True,
                    "information_bonus": max(0.0, strongest.intensity * 0.1),
                }
            ]

        return None, []

    @classmethod
    def _highest_local_stimulus(cls, context):
        current_location = context.current_location
        if current_location is None:
            return None
        local_stimuli = [
            stimulus
            for stimulus in context.nearby_stimuli
            if stimulus.location_key == current_location
        ]
        if not local_stimuli:
            return None
        return max(local_stimuli, key=lambda stimulus: stimulus.intensity)

    @classmethod
    def _has_critical_survival_need(cls, agent) -> bool:
        return (
            agent.hunger >= cls.CRITICAL_OVERRIDE_HUNGER
            or agent.fatigue >= cls.CRITICAL_OVERRIDE_FATIGUE
            or agent.energy <= cls.CRITICAL_OVERRIDE_ENERGY
        )

    @classmethod
    def _should_override_for_local_signal(
        cls, agent, context, planned_decision, reactive_decision
    ) -> bool:
        local_stimulus = cls._highest_local_stimulus(context)
        if local_stimulus is None:
            return False
        if local_stimulus.intensity < cls.LOCAL_SIGNAL_INTENSITY_THRESHOLD:
            return False
        if reactive_decision.action_type != "investigate":
            return False
        if reactive_decision.score < cls.LOCAL_SIGNAL_OVERRIDE_SCORE:
            return False
        if cls._has_critical_survival_need(agent):
            return False
        if planned_decision.action_type in {"eat", "rest"}:
            return False
        return True

    @classmethod
    def _reinforce_local_safety(cls, engine, agent, context) -> bool:
        current_location = context.current_location
        if current_location is None:
            return False

        if any(
            stimulus.location_key == current_location
            for stimulus in context.nearby_stimuli
        ):
            return False

        safe_belief = context.beliefs.get((current_location, "is", "safe"))
        danger_belief = context.beliefs.get((current_location, "is", "dangerous"))
        safe_confidence = safe_belief.confidence if safe_belief is not None else 0.0
        danger_confidence = (
            danger_belief.confidence if danger_belief is not None else 0.0
        )
        if safe_confidence >= cls.SAFETY_INFERENCE_SAFE_CAP:
            return False
        if danger_confidence >= cls.SAFETY_INFERENCE_DANGER_CAP:
            return False
        if agent.fear < cls.SAFETY_INFERENCE_MIN_FEAR:
            return False

        engine.belief_engine.infer(
            agent=agent,
            subject=current_location,
            predicate="is",
            object_value="safe",
            confidence=cls.SAFETY_INFERENCE_CONFIDENCE,
            current_tick=engine.world.tick,
        )
        agent.update_emotions(
            fear_delta=cls.SAFETY_INFERENCE_FEAR_REDUCTION,
            calm_delta=cls.SAFETY_INFERENCE_CALM_BOOST,
        )
        return True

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
                TheoryOfMind.update_mental_model(
                    agent, other.agent_id, recent_social_events
                )

            # 4. Meta-Cognition & Strategy
            if engine.world.tick % 5 == 0:
                pivot_log = StrategyManager.evaluate_strategy(agent, engine.rng)
                if pivot_log:
                    lines.append(f"strategy    -> {agent.name:<8} | pivot: {pivot_log}")

            # 5. Reputation
            if engine.world.tick % 10 == 0:
                ReputationManager.update_agent_reputation_view(
                    agent, engine.memory_store
                )

            # 6. Planning & Action
            context = engine._build_context(agent)
            planned_action_data = engine.planner.get_next_action(
                agent,
                engine.agents,
                context,
            )

            previous_goal = self._semantic_goal_name(agent.goal_stack, agent.goal)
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
                planned_decision.rule_modifier += float(
                    metadata.get("planner_rule_modifier", 0.0)
                )
                planned_decision.belief_modifier += float(
                    metadata.get("planner_belief_modifier", 0.0)
                )
                planned_decision.applied_rules.extend(
                    list(metadata.get("planner_applied_rules", []))
                )
                planned_decision.applied_rule_ids.extend(
                    list(metadata.get("planner_applied_rule_ids", []))
                )
                engine.decision_engine.score_proposal(agent, context, planned_decision)
                planned_decision.applied_rules = list(
                    dict.fromkeys(planned_decision.applied_rules)
                )
                planned_decision.applied_rule_ids = list(
                    dict.fromkeys(planned_decision.applied_rule_ids)
                )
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
                elif self._should_override_for_local_signal(
                    agent, context, planned_decision, reactive_decision
                ):
                    reactive_decision.metadata["override_reason"] = (
                        "local high-salience signal warrants investigation"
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
                decision, all_options = engine.decision_engine.choose_action(agent, context, return_all=True)
                decision.metadata.setdefault("decision_source", "reactive")

            action_line = engine.action_handler.execute(agent, decision)
            lines.append(action_line)

            # Goal Sync for UI
            if agent.goal_stack:
                agent.goal = self._semantic_goal_name(agent.goal_stack, agent.goal)
            else:
                agent.goal = self._normalize_goal_label(agent.goal)

            engine.action_handler._record_goal_change(agent, previous_goal, decision)

            # 7. Evolution
            evolution_log = EvolutionEngine.reflect_and_evolve(
                agent, engine.action_handler, engine.rng
            )
            if evolution_log:
                lines.append(f"evolve      -> {agent.name:<8} | {evolution_log}")

            # 8. Level 8: Proto-AGI Engines (Meta-Learning & Curiosity)
            if hasattr(engine, "meta_learning_engine") and hasattr(
                engine, "curiosity_engine"
            ):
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
                    hypothesis, possible_actions = self._build_curiosity_probe(
                        engine, agent, context
                    )
                    if hypothesis and possible_actions:
                        test_action = engine.curiosity_engine.choose_test_action(
                            agent, hypothesis, possible_actions
                        )
                        if test_action:
                            decision = ActionProposal(
                                action_type=test_action.action_type,
                                reason=f"curiosity test: {hypothesis.statement}",
                                predicted_outcome=test_action.expected_outcome,
                                target_location=test_action.target or context.current_location,
                                metadata={
                                    "decision_source": "curiosity",
                                    "curiosity_hypothesis_id": hypothesis.id,
                                },
                            )
                            action_line = engine.action_handler.execute(agent, decision)
                            lines.append(
                                f"curiosity   -> {agent.name:<8} | testing: {hypothesis.statement}"
                            )
                    elif self._reinforce_local_safety(engine, agent, context):
                        lines.append(
                            f"curiosity   -> {agent.name:<8} | infers {context.current_location} is safe"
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
                    outcome_score = engine.action_handler.last_outcomes.get(agent.agent_id, 0.0)
                    engine.causal_engine.record_outcome(agent.last_action, outcome_score)
                    
                    effect = f"result_{agent.last_action}"
                    engine.causal_engine.observe(agent.last_action, effect)
                    causal_explanation = engine.causal_engine.explain_event(effect)
                    if causal_explanation and engine.world.tick % 50 == 0:
                        agent.inner_monologue.append(causal_explanation)

            if hasattr(engine, "counterfactual_engine"):
                if agent.last_action and agent.last_action != "spawned":
                    outcome_score = engine.action_handler.last_outcomes.get(agent.agent_id, 0.0)
                    if 'all_options' in locals():
                        options_list = [{"action_type": o.action_type, "score": o.score} for o in all_options]
                        cf_thought = engine.counterfactual_engine.analyze_failure(
                            agent, agent.last_action, outcome_score, {}, options_list
                        )
                        if cf_thought and engine.world.tick % 30 == 0:
                            agent.inner_monologue.append(cf_thought)
                            lines.append(f"regret      -> {agent.name:<8} | {cf_thought}")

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
