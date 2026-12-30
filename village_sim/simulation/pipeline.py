from __future__ import annotations
from typing import TYPE_CHECKING, Any, List

import torch

from village_sim.agents.reputation import ReputationManager
from village_sim.cognition.evolution import EvolutionEngine
from village_sim.cognition.meta_learning import ContextOutcome
from village_sim.cognition.strategy import StrategyManager
from village_sim.cognition.tom import TheoryOfMind
from village_sim.cognition.metacognition import StrategySwitcher
from village_sim.cognition import ActionProposal
from village_sim.cognition.perception import SensoryFieldGenerator
from village_sim.cognition.mbrl_planner import compute_reward, StateEncoder
from village_sim.world.physics import ContinuousMovement
from village_sim.memory import MemoryEvent
from village_sim.cognition.global_workspace import CognitiveBid
from village_sim.simulation.baselines import get_controller
from village_sim.simulation.coefficients import COEFFICIENTS
from village_sim.simulation.constants import _clamp
from village_sim.cognition.gender_dimorphism import apply_gender_dimorphism_passive
from village_sim.cognition.suicide import SuicideEngine

if TYPE_CHECKING:
    from village_sim.simulation.engine import SimulationEngine
    from village_sim.agents.models import AgentState
    from village_sim.cognition.meta_learning import ContextOutcome


def _enrich_state_for_world_model(
    engine: SimulationEngine, agent: AgentState, state: dict[str, float]
) -> dict[str, float]:
    """Phase 36: Add extended state features for ExtendedWorldModel.

    Enriches a biological state snapshot with terrain, resource, and
    social context features.
    """
    # Terrain type from current location
    loc = engine.world.location_key_at(agent.position) or "unknown"
    location_codes = {
        "house": 1,
        "well": 2,
        "tavern": 3,
        "field": 4,
        "forest": 5,
        "quarry": 6,
        "meadow": 7,
        "archive": 8,
        "shrine": 9,
        "unknown": 0,
    }
    state["terrain_type"] = float(location_codes.get(loc, 0))

    # Resource density at location
    state["resource_density"] = _clamp(engine.world.available_resource(loc) / 5.0)

    # Nearby agents
    nearby = engine.agent_grid.query_radius(agent.position, radius=3)
    nearby = [a for a in nearby if a.agent_id != agent.agent_id and a.is_alive]
    state["nearby_agent_count"] = float(len(nearby))

    # Average trust toward nearby agents
    if nearby:
        avg_trust = sum(agent.trust_of(a.agent_id) for a in nearby) / len(nearby)
        state["avg_nearby_trust"] = _clamp(avg_trust)
    else:
        state["avg_nearby_trust"] = 0.5

    # Inventory size
    inventory = getattr(agent, "inventory", [])
    state["inventory_size"] = float(len(inventory))

    return state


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

        # Fix 2: Cultural Evolution — observe interactions for norm emergence
        if engine.world.tick % 2 == 0:
            for agent in engine.agents:
                if not agent.is_alive:
                    continue
                # Expanded action types + real outcomes
                if agent.last_action in {
                    "talk",
                    "trade",
                    "share",
                    "help",
                    "cooperate",
                    "gift",
                }:
                    outcome_score = engine.action_handler.last_outcomes.get(
                        agent.agent_id, 0.0
                    )
                    outcome = "success" if outcome_score > 0.0 else "conflict"
                    engine.emergent_norms_engine.observe_interaction(
                        agent.last_action, outcome, [agent.agent_id]
                    )
            active = engine.emergent_norms_engine.get_active_norms()
            if active:
                engine.memory_store.record_history_event(
                    engine.world.tick,
                    "emergent_norm",
                    f"Emergent norms: {', '.join(n.rule for n in active[:2])}",
                    0.3,
                )

        # Phase 21: Language Drift — record tokens from lexicon usage
        for agent in engine.agents:
            if agent.is_alive and agent.lexicon:
                tokens = list(agent.lexicon.keys())
                engine.language_drift.record_utterance(tokens)

        # Phase 23: Multi-Agent Redstone Execution
        if engine.world.voxel_world is not None and hasattr(
            engine, "redstone_project_manager"
        ):
            # Find agents with redstone construction goals
            redstone_agents: dict[str, list] = {}
            for agent in engine.agents:
                if not agent.is_alive:
                    continue
                for goal in getattr(agent, "goal_stack", []):
                    if goal.name == "build_redstone_circuit":
                        pattern_id = goal.metadata.get("pattern_id", "unknown")
                        redstone_agents.setdefault(pattern_id, []).append(agent)

            for pattern_id, agents in redstone_agents.items():
                if len(agents) < 2:
                    continue
                # Check if any of these agents already have an active project
                unassigned = [
                    a
                    for a in agents
                    if engine.redstone_project_manager.get_agent_project(a.agent_id)
                    is None
                ]
                if len(unassigned) < 2:
                    continue
                leader = unassigned[0]
                members = [a.agent_id for a in unassigned[:4]]
                project = engine.redstone_project_manager.register_project(
                    pattern_id=pattern_id,
                    components=["redstone", "lever", "piston"],
                    leader_id=leader.agent_id,
                    member_ids=members,
                    created_tick=engine.world.tick,
                )
                # Assign roles based on inventory
                inventories = {a.agent_id: a.inventory for a in unassigned[:4]}
                engine.redstone_project_manager.assign_roles(
                    project.project_id,
                    inventories,
                    social_graph=getattr(engine, "social_network", None),
                )
                lines.append(
                    f"rs_project  -> {leader.name:<8} | formed project {project.project_id} with {len(members)} members"
                )

        # Tier 3: Coalition negotiation at social interactions
        if engine.world.tick % 15 == 0 and hasattr(engine, "coalition_negotiator"):
            for agent in engine.agents:
                if not agent.is_alive:
                    continue
                for other in engine.agents:
                    if other.agent_id == agent.agent_id or not other.is_alive:
                        continue
                    trust = agent.trust_of(other.agent_id)
                    if trust > 0.6:
                        existing = engine.coalition_negotiator.get_active_alliances_for(
                            agent.agent_id
                        )
                        if not any(other.agent_id in a.members for a in existing):
                            terms = {
                                "no_attack_members": True,
                                "share_food": trust > 0.8,
                            }
                            alliance = engine.coalition_negotiator.propose_alliance(
                                agent.agent_id, other.agent_id, terms, trust
                            )
                            if alliance:
                                lines.append(
                                    f"coalition   -> {agent.name} forms alliance with {other.name}"
                                )

        # Tier 2: Myth evolution
        if engine.world.tick % 30 == 0 and hasattr(engine, "myth_engine"):
            myth_logs = engine.myth_engine.evolve_myths(engine.world.tick)
            lines.extend(myth_logs)

        return lines


class CulturalUpheavalPhase(SimulationPhase):
    """Phase 53d: Dedicated phase for managing cultural revolution and norm synthesis."""

    def run(self, engine: SimulationEngine) -> List[str]:
        lines = []
        if not hasattr(engine, "cultural_revolution"):
            return lines

        # 1. Intra-village conflict (existing logic)
        if engine.world.tick % 25 == 0:
            active_norms = engine.emergent_norms_engine.get_active_norms()
            conflict = engine.cultural_revolution.detect_norm_conflict(active_norms)
            if conflict:
                if not engine.cultural_revolution.upheaval_active:
                    msg = engine.cultural_revolution.trigger_upheaval(
                        conflict, engine.world.tick, location="village_center"
                    )
                    lines.append(f"revolution  -> {msg}")
                else:
                    resolution = engine.cultural_revolution.tick_upheaval(
                        engine.world.tick, engine.emergent_norms_engine
                    )
                    if resolution:
                        lines.append(f"revolution  -> {resolution}")

        # 2. Inter-village clash detection (Phase 53d)
        migrants = [
            a for a in engine.agents if a.is_alive and a.last_action == "migrated"
        ]
        if migrants and engine.world.tick % 50 == 0:
            # Check if migrants brought new norms (conceptually)
            # In Phase 53, this triggers social instability
            avg_despair = sum(a.despair for a in engine.agents if a.is_alive) / len(
                engine.agents
            )
            if avg_despair > 0.4:
                lines.append(
                    "revolution  -> Social instability rising due to cultural friction."
                )
                for a in engine.agents:
                    if a.is_alive:
                        a.update_emotions(fear_delta=0.05, calm_delta=-0.05)

        return lines

        # Tier 3: Coalition negotiation at social interactions
        if engine.world.tick % 15 == 0 and hasattr(engine, "coalition_negotiator"):
            for agent in engine.agents:
                if not agent.is_alive:
                    continue
                for other in engine.agents:
                    if other.agent_id == agent.agent_id or not other.is_alive:
                        continue
                    trust = agent.trust_of(other.agent_id)
                    if trust > 0.6:
                        existing = engine.coalition_negotiator.get_active_alliances_for(
                            agent.agent_id
                        )
                        if not any(other.agent_id in a.members for a in existing):
                            terms = {
                                "no_attack_members": True,
                                "share_food": trust > 0.8,
                            }
                            alliance = engine.coalition_negotiator.propose_alliance(
                                agent.agent_id, other.agent_id, terms, trust
                            )
                            if alliance:
                                lines.append(
                                    f"coalition   -> {agent.name} forms alliance with {other.name}"
                                )

        # Tier 2: Myth evolution
        if engine.world.tick % 30 == 0 and hasattr(engine, "myth_engine"):
            myth_logs = engine.myth_engine.evolve_myths(engine.world.tick)
            lines.extend(myth_logs)

        return lines


class _AgentTickState:
    """Shared mutable state for one agent's tick, passed between _step_* methods."""

    __slots__ = (
        "previous_goal",
        "state_before",
        "state_after",
        "decision",
        "all_options",
        "context",
        "context_tags",
    )

    def __init__(self) -> None:
        self.previous_goal: str = ""
        self.state_before: dict = {}
        self.state_after: dict = {}
        self.decision: "ActionProposal | None" = None
        self.all_options: list = []
        self.context: "Any | None" = None
        self.context_tags: "Any | None" = None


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
        # Phase 49: Goal Locking — high-ego agents ignore survival signals
        # to persist in their locked mission
        if hasattr(agent, "narrative_self") and agent.narrative_self is not None:
            if agent.narrative_self.is_goal_locked(getattr(agent, "current_tick", 0)):
                return False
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
        lines: list = []
        # Phase 45: Update social norms from population behavior
        if hasattr(engine, "norms_engine"):
            engine.norms_engine.update_norms()

        for agent in engine.agents:
            if not agent.is_alive:
                continue
            ts = _AgentTickState()
            if self._step_init(engine, agent, ts, lines):
                continue
            self._step_perception(engine, agent, ts, lines)
            self._step_social_modeling(engine, agent, ts, lines)
            self._step_metacognition(engine, agent, ts, lines)
            self._step_planning(engine, agent, ts, lines)
            if ts.decision is None:
                continue
            self._step_action_execution(engine, agent, ts, lines)
            self._step_learning(engine, agent, ts, lines)
            self._step_advanced_cognition(engine, agent, ts, lines)
            self._step_curriculum(engine, agent, lines)
        self._step_population_training(engine, lines)
        self._step_self_modification(engine, lines)
        return lines

    def _step_init(
        self,
        engine: SimulationEngine,
        agent: "AgentState",
        ts: _AgentTickState,
        lines: list,
    ) -> bool:
        """Biology, goal lifetime, belief decay. Returns True if agent died this tick."""
        if not agent.is_alive:
            return True  # agent died

        # Phase 28: Initialise state snapshot for counterfactual NFM
        ts.state_before: dict[str, float] = {}

        # Fix 1: Track goal lifetime to reduce churn
        current_root_goal = agent.goal_stack[0].name if agent.goal_stack else agent.goal
        if agent.current_goal_name != current_root_goal:
            agent.current_goal_name = current_root_goal
            agent.goal_lifetime_ticks = 0
        agent.goal_lifetime_ticks += 1

        # 1. Biology & Drift
        previous_alive = agent.is_alive
        agent.apply_passive_drift(engine.world.is_night)
        # Gender dimorphism: subtle baseline behavioral differences
        apply_gender_dimorphism_passive(agent)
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
            return True  # agent died

        # Suicide system: evaluate ideation and execution
        if agent.is_alive:
            if SuicideEngine.should_enter_ideation(agent):
                SuicideEngine.enter_ideation(agent, engine.world.tick)
                lines.append(
                    f"suicide_warn-> {agent.name:<8} | entered suicidal ideation"
                )
            elif agent.suicidal_ideation:
                # Check for intervention from nearby agents
                nearby = engine.agent_grid.query_radius(agent.position, radius=2)
                intervened = False
                for other in nearby:
                    if other.agent_id != agent.agent_id and other.is_alive:
                        if SuicideEngine.attempt_intervention(other, agent):
                            lines.append(
                                f"suicide_save-> {other.name:<8} | intervened to save {agent.name}"
                            )
                            intervened = True
                            break
                if not intervened and SuicideEngine.tick_ideation(
                    agent, engine.world.tick
                ):
                    suicide_lines = SuicideEngine.execute_suicide(
                        agent, engine.agents, engine.world.tick
                    )
                    lines.extend(suicide_lines)
                    engine.memory_store.record_event(
                        MemoryEvent(
                            tick=engine.world.tick,
                            location=engine.world.location_key_at(agent.position)
                            or agent.home_key,
                            agents_involved=[agent.agent_id],
                            event_type="agent_death",
                            emotional_intensity=1.0,
                            summary=f"{agent.name} died by suicide.",
                            metadata={"age": agent.age, "cause": "suicide"},
                        )
                    )
                    return True  # agent died

        # 2. Belief Decay
        engine.belief_engine.decay_agent_beliefs(agent, engine.world.tick)

        return False

    def _step_perception(
        self,
        engine: SimulationEngine,
        agent: "AgentState",
        ts: _AgentTickState,
        lines: list,
    ) -> None:
        # Phase 2: Sensory Field Generation
        agent.sensory_field = SensoryFieldGenerator.generate(
            agent, engine.world, engine.agents, size=5
        )

        # Phase 6: Visual Perception (CNN on rendered world view)
        if hasattr(engine, "visual_perception_manager"):
            vp = engine.visual_perception_manager.get_or_create(
                agent.agent_id, seed=engine.streams.seed_for(agent.agent_id)
            )
            agent.visual_features = vp.encode_view(
                engine.world, agent.position, engine.agents
            )

        # Phase 17: Adaptive Voxel Perception (3D CNN on local voxel volume)
        if engine.world.voxel_world is not None and hasattr(
            engine, "adaptive_perception_manager"
        ):
            from village_sim.cognition.adaptive_perception import (
                AdaptiveVoxelCNN,
                OnlinePerceptionTrainer,
                PerceptionExperienceBuffer,
            )
            from village_sim.cognition.voxel_perception import VoxelPerception
            from village_sim.voxel import BlockType

            # Get or create trainer and buffer for this agent
            if agent.agent_id not in engine.adaptive_perception_manager:
                model = AdaptiveVoxelCNN(
                    volume_size=8,
                    feature_dim=32,
                    num_block_types=len(BlockType),
                    seed=engine.streams.seed_for(agent.agent_id),
                )
                engine.adaptive_perception_manager[agent.agent_id] = {
                    "trainer": OnlinePerceptionTrainer(model, lr=1e-4),
                    "buffer": PerceptionExperienceBuffer(capacity=1000),
                }
            ap_entry = engine.adaptive_perception_manager[agent.agent_id]
            trainer = ap_entry["trainer"]
            buf = ap_entry["buffer"]

            # Extract local voxel volume
            vox_perception = VoxelPerception(
                engine.world.voxel_world, volume_size=8, output_dim=32
            )
            current_volume = vox_perception._extract_volume(agent.position)

            # Push experience if we have a previous volume
            prev_key = f"_prev_voxel_volume_{agent.agent_id}"
            prev_volume = getattr(engine, prev_key, None)
            if prev_volume is not None:
                reward = engine.action_handler.last_outcomes.get(agent.agent_id, 0.0)
                buf.push(prev_volume, agent.last_action, current_volume, reward, False)
                if len(buf) >= 16 and engine.world.tick % 20 == 0:
                    batch = buf.sample(16)
                    if batch is not None:
                        losses = trainer.train_step(batch)
                        if losses and engine.world.tick % 50 == 0:
                            lines.append(
                                f"voxel_train -> {agent.name:<8} | loss={losses['total_loss']:.4f}"
                            )
            setattr(engine, prev_key, current_volume.clone())

    def _step_social_modeling(
        self,
        engine: SimulationEngine,
        agent: "AgentState",
        ts: _AgentTickState,
        lines: list,
    ) -> None:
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

            # Phase 45: Norm Violation Observation
            if hasattr(engine, "norms_engine"):
                violation_log = engine.norms_engine.observe_violation(
                    agent, other, other.last_action or "idle"
                )
                if violation_log:
                    lines.append(f"scandal     -> {agent.name:<8} | {violation_log}")
                    # Phase 45: Inner Monologue reaction to taboo
                    agent.inner_monologue.append(
                        f"I can't believe {other.name} did that! It's against our ways."
                    )

            # Phase 46: Collective Ritual Synchronization
            if hasattr(engine, "ritual_transmission") and other.last_action in [
                "pray",
                "dance",
                "chant",
            ]:
                # If they are performing a ritualistic action, try to synchronize
                attachment = agent.attachment_of(other.agent_id)
                if attachment > 0.5 and engine.rng.random() < attachment:
                    # Sync rituals - pick the first one from other's rituals or global
                    ritual_ids = list(engine.ritual_transmission.rituals.keys())
                    if ritual_ids:
                        rid = ritual_ids[0]  # Simplified for now
                        boost = engine.ritual_transmission.synchronize_ritual(
                            rid, [agent.agent_id, other.agent_id]
                        )
                        if boost > 0.01:
                            lines.append(
                                f"ritual_sync -> {agent.name:<8} | joined {other.name} in ritual ({rid})"
                            )
                            agent.update_emotions(calm_delta=0.05, social_delta=0.05)
                            # Phase 46: Collective ego boost
                            if hasattr(agent, "narrative_self"):
                                agent.narrative_self.identity_traits["ego_strength"] = (
                                    min(
                                        1.0,
                                        agent.narrative_self.identity_traits[
                                            "ego_strength"
                                        ]
                                        + 0.02,
                                    )
                                )

    def _step_metacognition(
        self,
        engine: SimulationEngine,
        agent: "AgentState",
        ts: _AgentTickState,
        lines: list,
    ) -> None:
        # 4. Meta-Cognition & Strategy
        if engine.world.tick % 5 == 0:
            pivot_log = StrategyManager.evaluate_strategy(agent, engine.rng)
            if pivot_log:
                lines.append(f"strategy    -> {agent.name:<8} | pivot: {pivot_log}")

        # Phase 3: Deep Meta-Learning — modulate genetic weights from ts.context
        if hasattr(engine, "deep_meta_manager") and engine.world.tick % 10 == 0:
            alive_count = sum(1 for a in engine.agents if a.is_alive)
            avg_hunger = sum(a.hunger for a in engine.agents if a.is_alive) / max(
                1, alive_count
            )
            avg_energy = sum(a.energy for a in engine.agents if a.is_alive) / max(
                1, alive_count
            )
            meta = engine.deep_meta_manager.get_or_create(
                agent.agent_id, seed=engine.streams.seed_for(agent.agent_id)
            )
            modulation = meta.predict_modulation(
                engine.world.is_night,
                alive_count,
                avg_hunger,
                avg_energy,
                engine.world.available_resource("field"),
                engine.world.available_resource("forest"),
            )
            # Apply modulation as a gentle nudge to existing genetic weights
            for trait, factor in modulation.items():
                old = agent.genetic_weights.get(trait, 1.0)
                agent.genetic_weights[trait] = 0.8 * old + 0.2 * factor
            # Record target modulation for future training
            target = torch.tensor(
                [
                    agent.genetic_weights.get(t, 1.0)
                    for t in [
                        "hunger",
                        "fatigue",
                        "fear",
                        "curiosity",
                        "social",
                        "altruism",
                        "calm",
                    ]
                ],
                dtype=torch.float32,
            )
            ctx_vec = meta.encode_context(
                engine.world.is_night,
                alive_count,
                avg_hunger,
                avg_energy,
                engine.world.available_resource("field"),
                engine.world.available_resource("forest"),
            )
            meta.record(ctx_vec, target)

        # Phase 4: Recursive Theory of Mind — strategic simulation
        if engine.world.tick % 15 == 0:
            from village_sim.cognition.recursive_tom import RecursiveTheoryOfMind

            # Pick a random other agent to simulate
            others = [
                a for a in engine.agents if a.is_alive and a.agent_id != agent.agent_id
            ]
            if others:
                target = engine.rng.choice(others)
                # Simulate alliance value
                sim = RecursiveTheoryOfMind.simulate_alliance_formation(
                    agent, target.agent_id, depth=2
                )
                if sim["net_value"] > 0.3 and sim["alliance_value"] > 0.5:
                    lines.append(
                        f"tom_rec     -> {agent.name:<8} | sees {target.name} as good ally (value={sim['alliance_value']:.2f})"
                    )
                # Update recursive model based on last observation
                RecursiveTheoryOfMind.update_recursive_model(
                    agent,
                    target.agent_id,
                    agent.last_action,
                    "success" if agent.energy > 0.3 else "failure",
                )

        # Phase 39: Learned Theory of Mind — online training & prediction
        if engine.world.tick % 10 == 0:
            others = [
                a for a in engine.agents if a.is_alive and a.agent_id != agent.agent_id
            ]
            if (
                others
                and hasattr(agent, "tom_manager")
                and agent.tom_manager is not None
            ):
                target = engine.rng.choice(others)
                pred = agent.tom_manager.get_or_create(target.agent_id)
                my_state = {
                    "energy": agent.energy,
                    "hunger": agent.hunger,
                    "fear": agent.fear,
                }
                other_state = {
                    "energy": target.energy,
                    "hunger": target.hunger,
                    "fear": target.fear,
                }
                rel = {
                    "trust": agent.trust_of(target.agent_id),
                    "familiarity": agent.familiarity_of(target.agent_id),
                    "resentment": agent.resentment_of(target.agent_id),
                    "attachment": agent.attachment_of(target.agent_id),
                }
                ctx = {
                    "is_night": engine.world.is_night,
                    "resource_scarcity": 0.5,
                }
                probs = pred.predict(my_state, other_state, rel, ctx)
                # Record actual outcome for training
                label_map = {
                    "cooperate": 0,
                    "compete": 1,
                    "ignore": 2,
                    "deceive": 3,
                }
                actual_label = label_map.get(target.last_action, 2)
                pred.record(my_state, other_state, rel, ctx, actual_label)
                if pred.is_warm:
                    pred.train_step()
                    if engine.world.tick % 50 == 0:
                        top_action = max(probs, key=probs.get)
                        lines.append(
                            f"tom_pred    -> {agent.name:<8} | predicts {target.name} will {top_action} (conf={probs[top_action]:.2f})"
                        )
                # Phase 39: ToM surprise → attention spike
                if pred.is_warm and probs:
                    predicted_best = max(probs, key=probs.get)
                    if predicted_best != target.last_action:
                        surprise = 1.0 - probs.get(predicted_best, 0.0)
                        if surprise > pred.surprise_threshold:
                            agent.update_emotions(fear_delta=0.02)
                            lines.append(
                                f"tom_surprise-> {agent.name:<8} | {target.name} acted unexpectedly ({surprise:.2f})"
                            )

        # Phase 7: Tool Use & Knowledge Base Query
        if hasattr(engine, "tool_executor") and engine.world.tick % 20 == 0:
            from village_sim.cognition.phase7_tools import ProgramGenerator

            pg = ProgramGenerator()
            program = pg.generate(agent)
            for step in program:
                result = engine.tool_executor.execute(
                    agent, step["tool"], step.get("params", {})
                )
                if result:
                    lines.append(
                        f"tool_use    -> {agent.name:<8} | {step['tool']} -> {str(result)[:40]}"
                    )

        # Phase 5: Open-Ended Goal Generation
        # Phase 49: Goal Locking — skip new goals if locked
        goal_locked = (
            hasattr(agent, "narrative_self")
            and agent.narrative_self is not None
            and agent.narrative_self.is_goal_locked(engine.world.tick)
        )
        if hasattr(engine, "goal_generator_manager") and not goal_locked:
            gen = engine.goal_generator_manager.get_or_create(agent.agent_id)
            recent = engine.memory_store.recent_events_for_agent(
                agent.agent_id, limit=10
            )
            social_net = getattr(engine, "social_network", None)
            new_goals = gen.generate_goals(
                agent,
                engine.world.tick,
                recent,
                getattr(agent, "sensory_field", None),
                social_net,
            )
            for goal in new_goals:
                lines.append(
                    f"goal_gen    -> {agent.name:<8} | new goal: {goal.name} ({goal.motivation_type}, p={goal.priority:.2f})"
                )
            # Phase 31: Bridge intrinsic goals into HTN planner
            if agent.controller_type == "cognitive":
                htn_bridge = gen.to_htn_goal(agent)
                if htn_bridge is not None:
                    goal_data, weight = htn_bridge
                    engine.planner.submit_intrinsic_goal(goal_data, weight)
        elif goal_locked:
            lines.append(
                f"goal_lock   -> {agent.name:<8} | persisting in {agent.narrative_self.locked_goal}"
            )

        # 5. Reputation
        if engine.world.tick % 10 == 0:
            ReputationManager.update_agent_reputation_view(agent, engine.memory_store)

    def _step_planning(
        self,
        engine: SimulationEngine,
        agent: "AgentState",
        ts: _AgentTickState,
        lines: list,
    ) -> None:
        # 6. Planning & Action
        ts.previous_goal = self._semantic_goal_name(agent.goal_stack, agent.goal)
        ts.context = engine._build_context(agent)
        # Fix 1: Pass min_goal_lifetime into decision context
        ts.context.min_goal_lifetime = getattr(engine.config, "min_goal_lifetime", 0)

        if getattr(agent, "use_continuous_movement", False) and hasattr(
            engine, "continuous_action_manager"
        ):
            # Phase 6: Continuous action space
            cas = engine.continuous_action_manager.get_or_create(
                agent.agent_id, seed=engine.streams.seed_for(agent.agent_id)
            )
            # Build state vector from existing features + visual features
            state_parts = [
                StateEncoder.encode(
                    agent, ts.context, getattr(agent, "sensory_field", None)
                )
            ]
            if hasattr(agent, "visual_features"):
                state_parts.append(agent.visual_features)
            state_vec = (
                torch.cat(state_parts) if len(state_parts) > 1 else state_parts[0]
            )
            # Pad or trim to 128-dim expected by continuous policy
            if state_vec.shape[0] < 128:
                state_vec = torch.nn.functional.pad(
                    state_vec, (0, 128 - state_vec.shape[0])
                )
            else:
                state_vec = state_vec[:128]

            action = cas.choose_action(state_vec)
            ts.decision = ActionProposal(
                action_type="continuous",
                reason=f"continuous force=({action['force_x']:.2f},{action['force_y']:.2f}) i={action['interact']:.2f} r={action['rest']:.2f}",
                predicted_outcome="physics-based movement",
                target_location=ts.context.current_location,
            )
            ts.decision.metadata["continuous_action"] = action
            ts.decision.metadata.setdefault("decision_source", "continuous")
        elif agent.controller_type == "mbrl":
            # Phase 3: MBRL Planner override
            fm = engine.forward_model_manager.get_or_create(
                agent.agent_id, seed=engine.streams.seed_for(agent.agent_id)
            )
            mbrl = engine.mbrl_manager.get_or_create(
                agent.agent_id, forward_model=fm, seed=engine.streams.seed_for(agent.agent_id)
            )
            action_name, _ = mbrl.choose_action(
                agent, ts.context, getattr(agent, "sensory_field", None)
            )
            ts.decision = ActionProposal(
                action_type=action_name,
                reason="mbrl imagination + policy",
                predicted_outcome="maximizes imagined return",
                target_location=ts.context.current_location,
            )
            ts.decision.metadata.setdefault("decision_source", "mbrl")
        elif agent.controller_type != "cognitive":
            # Phase 1: Baseline controller override
            controller = get_controller(
                agent.controller_type, engine.streams.get("random_controller")
            )
            ts.decision = controller.choose_action(agent, engine)
            ts.decision.metadata.setdefault(
                "decision_source", f"baseline_{agent.controller_type}"
            )
        else:
            # Default cognitive pipeline
            planned_action_data = engine.planner.get_next_action(
                agent,
                engine.agents,
                ts.context,
            )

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
                engine.decision_engine.score_proposal(
                    agent, ts.context, planned_decision
                )
                planned_decision.applied_rules = list(
                    dict.fromkeys(planned_decision.applied_rules)
                )
                planned_decision.applied_rule_ids = list(
                    dict.fromkeys(planned_decision.applied_rule_ids)
                )
                ts.decision = planned_decision

                reactive_decision = engine.decision_engine.choose_action(
                    agent, ts.context
                )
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
                    ts.decision = reactive_decision
                elif self._should_override_for_local_signal(
                    agent, ts.context, planned_decision, reactive_decision
                ):
                    reactive_decision.metadata["override_reason"] = (
                        "local high-salience signal warrants investigation"
                    )
                    ts.decision = reactive_decision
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
                    ts.decision = reactive_decision
            else:
                ts.decision, ts.all_options = engine.decision_engine.choose_action(
                    agent, ts.context, return_all=True
                )
                ts.decision.metadata.setdefault("decision_source", "reactive")

        # Phase 40: Global Workspace — cognitive coalition arbitration
        if hasattr(engine, "global_workspace") and engine.global_workspace is not None:
            engine.global_workspace.clear()
            # Bid from current ts.decision source
            engine.global_workspace.submit_bid(
                CognitiveBid(
                    module_name=ts.decision.metadata.get("decision_source", "unknown"),
                    proposed_action=ts.decision.action_type,
                    confidence=0.7,
                    utility_estimate=getattr(ts.decision, "score", 0.5),
                    urgency=agent.hunger if agent.hunger > 0.7 else 0.3,
                )
            )
            # Phase 42c: Meta-reasoner bid
            if hasattr(agent, "meta_reasoner") and agent.meta_reasoner is not None:
                meta_bid = agent.meta_reasoner.make_bid(
                    {
                        "hunger": agent.hunger,
                        "fatigue": agent.fatigue,
                        "fear": agent.fear,
                        "curiosity": agent.curiosity,
                    },
                    {
                        "nearby_agent_count": len(ts.context.nearby_agents)
                        if ts.context is not None
                        else 0,
                        "active_hypothesis": bool(
                            getattr(agent, "curiosity_hypotheses", [])
                        ),
                    },
                )
                engine.global_workspace.submit_bid(
                    CognitiveBid(
                        module_name=meta_bid["module_name"],
                        proposed_action=meta_bid["proposed_action"],
                        confidence=meta_bid["confidence"],
                        utility_estimate=meta_bid["utility_estimate"],
                        urgency=meta_bid["urgency"],
                        metadata=meta_bid["metadata"],
                    )
                )
            # Phase 40 depth: HTN bid
            if agent.goal_stack:
                top_goal = agent.goal_stack[-1]
                engine.global_workspace.submit_bid(
                    CognitiveBid(
                        module_name="htn_planner",
                        proposed_action=top_goal.name,
                        confidence=0.6,
                        utility_estimate=top_goal.priority,
                        urgency=0.4,
                    )
                )
            # Phase 40 depth: MBRL bid
            if agent.controller_type == "mbrl" and hasattr(engine, "mbrl_manager"):
                fm = engine.forward_model_manager.get(agent.agent_id)
                mbrl = engine.mbrl_manager.get(agent.agent_id)
                if mbrl is not None and fm is not None:
                    imagined = mbrl.imagine_rollout(agent, ts.context, steps=3)
                    if imagined:
                        best = max(imagined, key=lambda x: x.get("value", 0))
                        engine.global_workspace.submit_bid(
                            CognitiveBid(
                                module_name="mbrl",
                                proposed_action=best.get("action", "wait"),
                                confidence=min(1.0, best.get("value", 0.5)),
                                utility_estimate=best.get("value", 0.5),
                                urgency=0.5,
                            )
                        )
            # Phase 40 depth: ToM bid
            if hasattr(agent, "tom_manager") and agent.tom_manager is not None:
                tom_preds = []
                for other in engine.agents:
                    if other.agent_id != agent.agent_id and other.is_alive:
                        pred = agent.tom_manager.get(other.agent_id)
                        if pred is not None and pred.is_warm:
                            tom_preds.append((other.agent_id, pred.surprise_threshold))
                if tom_preds:
                    most_surprising = max(tom_preds, key=lambda x: x[1])
                    engine.global_workspace.submit_bid(
                        CognitiveBid(
                            module_name="tom",
                            proposed_action="investigate",
                            confidence=min(1.0, most_surprising[1]),
                            utility_estimate=most_surprising[1] * 0.5,
                            urgency=0.6,
                        )
                    )
            # Phase 40 depth: Causal bid
            if hasattr(agent, "causal_engine") and agent.causal_engine is not None:
                causes = agent.causal_engine.list_causes("success")
                if causes:
                    top_cause = max(causes, key=lambda c: c[1])
                    engine.global_workspace.submit_bid(
                        CognitiveBid(
                            module_name="causal",
                            proposed_action=top_cause[0],
                            confidence=top_cause[1],
                            utility_estimate=top_cause[1],
                            urgency=0.4,
                        )
                    )
            # Phase 40 depth: Curiosity bid
            if hasattr(agent, "curiosity_hypotheses") and agent.curiosity_hypotheses:
                hyp = agent.curiosity_hypotheses[-1]
                engine.global_workspace.submit_bid(
                    CognitiveBid(
                        module_name="curiosity",
                        proposed_action="experiment",
                        confidence=0.5,
                        utility_estimate=hyp.get("confidence", 0.5),
                        urgency=0.7,
                    )
                )
            # Phase 40 depth: Attention bid
            if hasattr(agent, "attention") and agent.attention is not None:
                salience = agent.attention.compute_salience(
                    agent, engine.world, getattr(agent, "sensory_field", None)
                )
                if salience:
                    top = max(salience.items(), key=lambda x: x[1])
                    engine.global_workspace.submit_bid(
                        CognitiveBid(
                            module_name="attention",
                            proposed_action=f"focus_{top[0]}",
                            confidence=min(1.0, top[1]),
                            utility_estimate=top[1],
                            urgency=top[1],
                        )
                    )
            broadcast = engine.global_workspace.run_cycle()
            if broadcast.get("ignition") and broadcast.get("winning_action"):
                winner = broadcast["winning_action"]
                if winner != ts.decision.action_type:
                    lines.append(
                        f"workspace   -> {agent.name:<8} | ignition: {ts.decision.action_type} -> {winner}"
                    )
                    ts.decision.metadata["original_action"] = ts.decision.action_type
                    ts.decision.action_type = winner
                    ts.decision.metadata["workspace_override"] = True
                    # Phase 40: Eureka → inner monologue
                    agent.inner_monologue.append(
                        f"Eureka! Workspace decided I should {winner} instead."
                    )

        # Fix 5: Force ts.context tags for night and scenario
        ts.context_tags: dict[str, Any] = {}
        if engine.world.is_night:
            ts.context_tags["is_night"] = True
        if getattr(engine.config, "scenario_name", "baseline") != "baseline":
            ts.context_tags["scenario_name"] = engine.config.scenario_name
        if ts.context_tags:
            ts.decision.metadata.setdefault("ts.context_tags", ts.context_tags)

    def _step_action_execution(
        self,
        engine: SimulationEngine,
        agent: "AgentState",
        ts: _AgentTickState,
        lines: list,
    ) -> None:
        # Phase 1/36: Capture state before action for forward model
        ts.state_before = engine.action_handler._state_snapshot(agent)
        ts.state_before["age"] = agent.age
        ts.state_before["is_night"] = engine.world.is_night
        ts.state_before = _enrich_state_for_world_model(engine, agent, ts.state_before)

        # Phase 29: Pre-action norm violation check
        if hasattr(engine, "emergent_norms_engine") and engine.emergent_norms_engine:
            for norm in engine.emergent_norms_engine.get_active_norms():
                if (
                    ts.decision.action_type in norm.rule
                    and norm.rule not in agent.internalized_norms
                ):
                    # Violation penalty
                    penalty = 0.10 * norm.strength
                    agent.update_emotions(fear_delta=penalty)
                    agent.calm = _clamp(agent.calm - penalty * 0.5)
                    agent.norm_violations.append(norm.rule)
                    norm.violation_count += 1

        # Phase 6: Execute continuous action or discrete action
        if (
            getattr(agent, "use_continuous_movement", False)
            and ts.decision.action_type == "continuous"
        ):
            cont_action = ts.decision.metadata.get("continuous_action", {})
            action_line = ContinuousMovement.apply_action(
                agent,
                cont_action.get("force_x", 0.0),
                cont_action.get("force_y", 0.0),
                engine.world.width,
                engine.world.height,
            )
            lines.append(action_line)
        else:
            action_line = engine.action_handler.execute(agent, ts.decision)
            lines.append(action_line)

        # Phase 1/36: Record experience for extended world model
        if hasattr(engine, "forward_model_manager"):
            ts.state_after = engine.action_handler._state_snapshot(agent)
            ts.state_after["age"] = agent.age
            ts.state_after["is_night"] = engine.world.is_night
            ts.state_after = _enrich_state_for_world_model(
                engine, agent, ts.state_after
            )
            loc = engine.world.location_key_at(agent.position) or "unknown"
            fm = engine.forward_model_manager.get_or_create(
                agent.agent_id, seed=engine.streams.seed_for(agent.agent_id)
            )
            fm.record_experience(
                ts.state_before, ts.state_after, ts.decision.action_type, loc
            )

        # Phase 3: MBRL transition recording (all agents learn in background)
        if hasattr(engine, "mbrl_manager") and hasattr(engine, "forward_model_manager"):
            fm = engine.forward_model_manager.get_or_create(
                agent.agent_id, seed=engine.streams.seed_for(agent.agent_id)
            )
            mbrl = engine.mbrl_manager.get_or_create(
                agent.agent_id, forward_model=fm, seed=engine.streams.seed_for(agent.agent_id)
            )
            ts.state_after = engine.action_handler._state_snapshot(agent)
            reward = compute_reward(ts.state_before, ts.state_after, agent.is_alive)
            state_vec = StateEncoder.encode(
                agent, ts.context, getattr(agent, "sensory_field", None)
            )
            mbrl.record_transition(state_vec, ts.decision.action_type, reward)

        # Phase 20: Metacognition — record outcome and evaluate strategy switching
        if (
            hasattr(agent, "metacognitive_monitor")
            and agent.metacognitive_monitor is not None
        ):
            outcome_score = engine.action_handler.last_outcomes.get(agent.agent_id, 0.0)
            success = outcome_score > 0.0
            # Fix 3: Record under controller_type for consistent strategy tracking
            # Use lenient success threshold (-0.2) for harsh scenarios
            success = outcome_score >= -0.2
            agent.metacognitive_monitor.record_outcome(
                agent.controller_type,
                success=success,
                reward=outcome_score,
                tick=engine.world.tick,
            )
            if engine.world.tick % 10 == 0:
                switch = StrategySwitcher.apply(
                    agent,
                    agent.metacognitive_monitor,
                    rng=engine.streams.get("metacognition"),
                )
                if switch:
                    lines.append(
                        f"meta_switch -> {agent.name:<8} | switched to {switch} strategy"
                    )

    def _step_learning(
        self,
        engine: SimulationEngine,
        agent: "AgentState",
        ts: _AgentTickState,
        lines: list,
    ) -> None:
        # Phase 42a/44: Narrative identity — record significant events with causal attribution
        if hasattr(agent, "narrative_self") and agent.narrative_self is not None:
            outcome_score = engine.action_handler.last_outcomes.get(agent.agent_id, 0.0)
            event_type = agent.last_action or "idle"

            # Phase 44: Calculate Causal Attribution
            attribution = None
            if hasattr(engine, "counterfactual_engine") and hasattr(
                engine, "forward_model_manager"
            ):
                nfm = engine.forward_model_manager.get(agent.agent_id)
                attribution = engine.counterfactual_engine.evaluate_agency(
                    agent,
                    event_type,
                    ts.state_after
                    if hasattr(ts, "state_after")
                    else {},  # Actual deltas captured here
                    ts.state_before,
                    nfm=nfm,
                    location=engine.world.location_key_at(agent.position) or "unknown",
                )

            interp = (
                f"I {event_type} and it felt {'good' if outcome_score > 0 else 'bad'}"
            )
            valence = max(-1.0, min(1.0, outcome_score))

            agent.narrative_self.add_event(
                engine.world.tick, event_type, interp, valence, attribution=attribution
            )
            if engine.world.tick % 100 == 0:
                summary = agent.narrative_self.get_identity_summary()
                if summary and summary != "No story yet.":
                    lines.append(f"narrative   -> {agent.name:<8} | {summary}")

        # Phase 30: Attention relevance feedback
        if hasattr(engine, "attention_engine") and agent.attention_focus:
            outcome_score = engine.action_handler.last_outcomes.get(agent.agent_id, 0.0)
            for focus in agent.attention_focus:
                engine.attention_engine.apply_relevance_feedback(
                    agent, focus, outcome_score
                )

        # Phase 31: Intrinsic goal progress feedback
        if hasattr(engine, "goal_generator_manager"):
            gen = engine.goal_generator_manager.get(agent.agent_id)
            if gen is not None and agent.completed_intrinsic_goals:
                for goal_name in agent.completed_intrinsic_goals:
                    gen.update_progress(goal_name, 1.0)
                agent.completed_intrinsic_goals.clear()

        # Phase 3: Neural Causal Discovery recording
        if hasattr(engine, "neural_causal_manager"):
            state_delta = torch.tensor(
                [
                    ts.state_after["hunger"] - ts.state_before["hunger"],
                    ts.state_after["fatigue"] - ts.state_before["fatigue"],
                    ts.state_after["energy"] - ts.state_before["energy"],
                    ts.state_after["health"] - ts.state_before["health"],
                    ts.state_after["fear"] - ts.state_before["fear"],
                    ts.state_after["calm"] - ts.state_before["calm"],
                    ts.state_after.get("curiosity", 0.0)
                    - ts.state_before.get("curiosity", 0.0),
                ],
                dtype=torch.float32,
            )
            state_before_vec = torch.tensor(
                [
                    ts.state_before["hunger"],
                    ts.state_before["fatigue"],
                    ts.state_before["energy"],
                    ts.state_before["health"],
                    ts.state_before["fear"],
                    ts.state_before["calm"],
                    ts.state_before.get("curiosity", 0.0),
                ],
                dtype=torch.float32,
            )
            causal_engine = engine.neural_causal_manager.get_or_create(
                agent.agent_id, seed=engine.streams.seed_for(agent.agent_id)
            )
            causal_engine.record_transition(state_before_vec, state_delta)

        # Phase 2: Action Invention tracking
        if hasattr(engine, "action_invention"):
            tracker = engine.action_invention.get_or_create(agent.agent_id)
            outcome_score = engine.action_handler.last_outcomes.get(agent.agent_id, 0.0)
            tracker.record_primitive(agent.last_action, outcome_score)
            agent.recent_primitive_actions.append(agent.last_action)
            if len(agent.recent_primitive_actions) > 20:
                agent.recent_primitive_actions.pop(0)

        # Fix 4: Extra rule induction in AgentCognitionPhase every N ticks
        if (
            engine.world.tick % getattr(engine.config, "rule_induction_interval", 10)
            == 0
        ):
            induction = engine.rule_inducer.process_agent(
                agent,
                current_tick=engine.world.tick,
                lookback=engine.config.reflection_lookback,
            )
            for rule in induction.promoted_rules[:1]:
                lines.append(
                    f"induce      -> {agent.name:<8} | {rule.rule_text} | origin={rule.origin_type}"
                )

        # Goal Sync for UI
        if agent.goal_stack:
            agent.goal = self._semantic_goal_name(agent.goal_stack, agent.goal)
        else:
            agent.goal = self._normalize_goal_label(agent.goal)

        engine.action_handler._record_goal_change(agent, ts.previous_goal, ts.decision)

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
            weight_adj = engine.meta_learning_engine.compute_inverse_weight_adjustment(
                agent, outcome
            )
            if weight_adj:
                engine.meta_learning_engine.apply_weight_gradients(
                    agent, weight_adj, learning_rate=0.05
                )

            # Curiosity-driven hypothesis testing
            if agent.curiosity > 0.5 and engine.world.tick % 10 == 0:
                hypothesis, possible_actions = self._build_curiosity_probe(
                    engine, agent, ts.context
                )
                if hypothesis and possible_actions:
                    test_action = engine.curiosity_engine.choose_test_action(
                        agent, hypothesis, possible_actions
                    )
                    if test_action:
                        ts.decision = ActionProposal(
                            action_type=test_action.action_type,
                            reason=f"curiosity test: {hypothesis.statement}",
                            predicted_outcome=test_action.expected_outcome,
                            target_location=test_action.target
                            or ts.context.current_location,
                            metadata={
                                "decision_source": "curiosity",
                                "curiosity_hypothesis_id": hypothesis.id,
                            },
                        )
                        engine.action_handler.execute(agent, ts.decision)
                        lines.append(
                            f"curiosity   -> {agent.name:<8} | testing: {hypothesis.statement}"
                        )
                elif self._reinforce_local_safety(engine, agent, ts.context):
                    lines.append(
                        f"curiosity   -> {agent.name:<8} | infers {ts.context.current_location} is safe"
                    )

        # Phase 42b: Autonomous Experiment Design
        if (
            hasattr(agent, "experiment_designer")
            and agent.experiment_designer is not None
        ):
            active_designs = agent.experiment_designer.get_active_designs()
            for design in active_designs:
                if design.status == "pending":
                    agent.experiment_designer.start_experiment(design)
                    lines.append(
                        f"exp_design  -> {agent.name:<8} | started: {design.hypothesis}"
                    )
                elif design.status == "running":
                    outcome = {
                        "hunger": agent.hunger,
                        "energy": agent.energy,
                        "fatigue": agent.fatigue,
                        "health": agent.health,
                    }
                    condition = "a" if engine.world.tick % 2 == 0 else "b"
                    agent.experiment_designer.record_outcome(design, condition, outcome)
                    if (
                        len(design.results.get(f"outcome_{condition}", []))
                        >= design.steps
                    ):
                        result = agent.experiment_designer.complete(design)
                        if result:
                            lines.append(
                                f"exp_result  -> {agent.name:<8} | {result['conclusion']}"
                            )
            if (
                agent.curiosity > 0.5
                and engine.world.tick % 20 == 0
                and ts.context is not None
            ):
                from village_sim.cognition.curiosity import Hypothesis

                # Create components for hypothesis structure
                subject = agent.agent_id
                predicate = "improves"
                obj = "energy"
                statement = f"does {agent.last_action} improve energy"

                hyp = Hypothesis(
                    id=f"exp_{agent.agent_id}_{engine.world.tick}",
                    statement=statement,
                    subject=subject,
                    predicate=predicate,
                    object_value=obj,
                )
                design = agent.experiment_designer.design_from_hypothesis(
                    hyp.statement,
                    {"location": ts.context.current_location or "unknown"},
                )
                if design:
                    lines.append(
                        f"exp_design  -> {agent.name:<8} | designed experiment for: {design.hypothesis}"
                    )

    def _step_advanced_cognition(
        self,
        engine: SimulationEngine,
        agent: "AgentState",
        ts: _AgentTickState,
        lines: list,
    ) -> None:
        # 9. Level 11: Advanced Cognition (Causal, Counterfactual, etc.)
        if hasattr(engine, "attention_engine"):
            # Phase 30: Pass sensory field and NFM surprise to attention
            nfm_surprise = None
            if hasattr(engine, "forward_model_manager"):
                nfm = engine.forward_model_manager.get(agent.agent_id)
                if nfm is not None and nfm.is_warm:
                    # Use last prediction error as surprise signal
                    nfm_surprise = {
                        "general": getattr(nfm, "_last_prediction_error", 0.0),
                    }
            salience = engine.attention_engine.compute_salience(
                agent,
                engine.world,
                sensory_field=getattr(agent, "sensory_field", None),
                nfm_surprise=nfm_surprise,
            )
            engine.attention_engine.update_attention_focus(agent, salience)

        if hasattr(engine, "working_memory_engine"):
            engine.working_memory_engine.clear_expired_tasks(agent, engine.world.tick)

        if hasattr(engine, "causal_engine"):
            if agent.last_action and agent.last_action != "spawned":
                outcome_score = engine.action_handler.last_outcomes.get(
                    agent.agent_id, 0.0
                )
                # Phase 32: Mark as interventional if agent was pursuing an experiment goal
                is_interventional = False
                if agent.goal_stack:
                    top_goal = agent.goal_stack[-1].name if agent.goal_stack else ""
                    is_interventional = "experiment" in top_goal.lower()
                engine.causal_engine.record_outcome(
                    agent.last_action, outcome_score, is_interventional
                )

                effect = f"result_{agent.last_action}"
                engine.causal_engine.observe(
                    agent.last_action, effect, is_interventional
                )
                causal_explanation = engine.causal_engine.explain_event(effect)
                if causal_explanation and engine.world.tick % 50 == 0:
                    agent.inner_monologue.append(causal_explanation)

        if hasattr(engine, "counterfactual_engine"):
            if agent.last_action and agent.last_action != "spawned":
                outcome_score = engine.action_handler.last_outcomes.get(
                    agent.agent_id, 0.0
                )
                if hasattr(ts, "all_options") and ts.all_options:
                    options_list = [
                        {"action_type": o.action_type, "score": o.score}
                        for o in ts.all_options
                    ]
                    nfm = None
                    if hasattr(engine, "forward_model_manager"):
                        nfm = engine.forward_model_manager.get(agent.agent_id)
                    loc = engine.world.location_key_at(agent.position) or "unknown"
                    # Phase 37: Compute actual deltas for abductive counterfactual
                    actual_deltas = None
                    if ts.state_before and ts.state_after:
                        actual_deltas = {
                            "delta_hunger": ts.state_after["hunger"]
                            - ts.state_before["hunger"],
                            "delta_fatigue": ts.state_after["fatigue"]
                            - ts.state_before["fatigue"],
                            "delta_energy": ts.state_after["energy"]
                            - ts.state_before["energy"],
                            "delta_health": ts.state_after["health"]
                            - ts.state_before["health"],
                            "delta_fear": ts.state_after["fear"]
                            - ts.state_before["fear"],
                            "delta_calm": ts.state_after["calm"]
                            - ts.state_before["calm"],
                        }
                    cf_thought = engine.counterfactual_engine.analyze_failure(
                        agent,
                        agent.last_action,
                        outcome_score,
                        ts.state_before,
                        options_list,
                        nfm=nfm,
                        location=loc,
                        causal_engine=getattr(engine, "causal_engine", None),
                        actual_deltas=actual_deltas,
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
                # Phase 33: Pass rich ts.context for belief-conditioned monologue
                agent_beliefs = (
                    engine.memory_store.list_beliefs(agent.agent_id)
                    if hasattr(engine, "memory_store")
                    else None
                )
                commentary = engine.self_monitoring_engine.generate_self_commentary(
                    agent,
                    beliefs=agent_beliefs,
                    goal_stack=agent.goal_stack,
                    mental_models=agent.mental_models,
                )
                if commentary:
                    agent.inner_monologue.append(commentary)

    def _step_population_training(self, engine: SimulationEngine, lines: list) -> None:
        # Phase 38: Concept formation — ingest beliefs every 50 ticks
        if hasattr(engine, "concept_formation_engine") and engine.world.tick % 50 == 0:
            for agent in engine.agents:
                if not agent.is_alive:
                    continue
                if hasattr(engine, "memory_store"):
                    beliefs = engine.memory_store.list_beliefs(agent.agent_id)
                    new_concepts = engine.concept_formation_engine.ingest_beliefs(
                        [
                            {
                                "belief_id": b.belief_id,
                                "subject": b.subject,
                                "predicate": b.predicate,
                                "object": b.object,
                                "confidence": b.confidence,
                            }
                            for b in beliefs
                        ]
                    )
                    for concept in new_concepts:
                        lines.append(
                            f"concept     -> {agent.name:<8} | formed '{concept.name}' "
                            f"({len(concept.members)} beliefs, conf={concept.confidence:.2f})"
                        )

        # Phase 41: Structural analogy — cross-domain transfer
        if hasattr(engine, "structural_analogy_engine") and engine.world.tick % 50 == 0:
            for agent in engine.agents:
                if not agent.is_alive:
                    continue
                if hasattr(engine, "memory_store"):
                    beliefs = engine.memory_store.list_beliefs(agent.agent_id)
                    if beliefs:
                        rs = engine.structural_analogy_engine.build_from_beliefs(
                            f"agent_{agent.agent_id}",
                            [
                                {
                                    "subject": b.subject,
                                    "predicate": b.predicate,
                                    "object": b.object,
                                }
                                for b in beliefs
                            ],
                        )
                        engine.structural_analogy_engine.register_domain(
                            f"agent_{agent.agent_id}", rs
                        )
            domains = list(engine.structural_analogy_engine.structures.keys())
            if len(domains) >= 2:
                engine.rng.shuffle(domains)
                for i in range(0, min(len(domains) - 1, 2), 2):
                    src, tgt = domains[i], domains[i + 1]
                    inferences = engine.structural_analogy_engine.cross_domain_transfer(
                        src, tgt
                    )
                    for inf in inferences:
                        lines.append(
                            f"analogy     -> {src:<8} | -> {tgt} | inf={inf['source_edge']} (conf={inf['confidence']:.2f})"
                        )

        # Phase 1/36: Extended World Model training step (staggered: every 2 ticks)
        if hasattr(engine, "forward_model_manager") and engine.world.tick % 2 == 0:
            losses = engine.forward_model_manager.train_all()
            for aid, loss in losses.items():
                if loss is not None and loss > 0.0:
                    agent_name = next(
                        (a.name for a in engine.agents if a.agent_id == aid), aid
                    )
                    lines.append(f"nfm_train   -> {agent_name:<8} | loss={loss:.4f}")

        # Phase 3: MBRL training step (staggered: every 3 ticks)
        if hasattr(engine, "mbrl_manager") and engine.world.tick % 3 == 0:
            mbrl_losses = engine.mbrl_manager.train_all()
            for aid, loss in mbrl_losses.items():
                if loss is not None and loss > 0.0:
                    agent_name = next(
                        (a.name for a in engine.agents if a.agent_id == aid), aid
                    )
                    lines.append(f"mbrl_train  -> {agent_name:<8} | loss={loss:.4f}")

        # Phase 3: Deep Meta-Learning training step (staggered: every 5 ticks)
        if hasattr(engine, "deep_meta_manager") and engine.world.tick % 5 == 0:
            meta_losses = engine.deep_meta_manager.train_all()
            for aid, loss in meta_losses.items():
                if loss is not None and loss > 0.0:
                    agent_name = next(
                        (a.name for a in engine.agents if a.agent_id == aid), aid
                    )
                    lines.append(f"meta_train  -> {agent_name:<8} | loss={loss:.4f}")

        # Phase 3: Neural Causal Discovery training step (staggered: every 7 ticks)
        if hasattr(engine, "neural_causal_manager") and engine.world.tick % 7 == 0:
            causal_losses = engine.neural_causal_manager.train_all()
            for aid, loss in causal_losses.items():
                if loss is not None and loss > 0.0:
                    agent_name = next(
                        (a.name for a in engine.agents if a.agent_id == aid), aid
                    )
                    lines.append(f"causal_train-> {agent_name:<8} | loss={loss:.4f}")
                    # Log learned causal edges if available
                    engine_causal = engine.neural_causal_manager.get(aid)
                    if engine_causal is not None:
                        graph = engine_causal.get_causal_graph()
                        if graph:
                            top_edge = max(graph.items(), key=lambda x: x[1])
                            lines.append(
                                f"causal_edge -> {agent_name:<8} | {top_edge[0][0]} -> {top_edge[0][1]} ({top_edge[1]:.2f})"
                            )

    def _step_curriculum(
        self,
        engine: SimulationEngine,
        agent: "AgentState",
        lines: list,
    ) -> None:
        """Tier 3: Autonomous curriculum generation per agent."""
        if not hasattr(agent, "autonomous_curriculum"):
            from village_sim.cognition.curriculum import AutonomousCurriculum

            agent.autonomous_curriculum = AutonomousCurriculum()

        if engine.world.tick % 50 == 0:
            recent_fails = [
                e for e in agent.experiences[-20:] if e.get("outcome") == "failure"
            ]
            rules = [
                r.rule_text
                for r in engine.memory_store.list_rules(agent.agent_id, limit=20)
            ]
            gaps = agent.autonomous_curriculum.assess_gaps(recent_fails, rules)
            if gaps:
                agent.autonomous_curriculum.generate_curriculum(gaps)
                next_obj = agent.autonomous_curriculum.get_next_learning_objective()
                if next_obj:
                    lines.append(
                        f"curriculum  -> {agent.name:<8} | learning: {next_obj.topic} (diff={next_obj.estimated_difficulty:.2f})"
                    )

    def _step_self_modification(self, engine: SimulationEngine, lines: list) -> None:
        # Phase 5/34: Self-Modification — agents adjust cognitive weights
        if engine.world.tick % 25 == 0:
            if hasattr(engine, "self_modifier"):
                for agent in engine.agents:
                    if not agent.is_alive:
                        continue

                    # Phase 34: Update previous adjustment outcome
                    last_perf = getattr(agent, "_last_self_mod_perf", None)
                    if last_perf is not None:
                        current_perf = engine.self_modifier.evaluate_recent_performance(
                            agent
                        )
                        outcome_delta = current_perf["plan_success"] - last_perf.get(
                            "plan_success", 0.5
                        )
                        engine.self_modifier.update_outcome(
                            agent.agent_id, outcome_delta
                        )
                        agent._last_self_mod_perf = None

                    # Phase 34: Pass NFM and causal engine for counterfactual + causal proposals
                    nfm = None
                    if hasattr(engine, "forward_model_manager"):
                        nfm = engine.forward_model_manager.get(agent.agent_id)
                    loc = engine.world.location_key_at(agent.position) or "unknown"
                    adj = engine.self_modifier.adjust_cognitive_weights(
                        agent, nfm=nfm, location=loc, tick=engine.world.tick
                    )
                    if adj:
                        if adj.get("__rollback__"):
                            lines.append(
                                f"self_mod    -> {agent.name:<8} | ROLLBACK due to degradation"
                            )
                        else:
                            lines.append(
                                f"self_mod    -> {agent.name:<8} | adjusted: {', '.join(f'{k}={v:+.3f}' for k, v in adj.items())}"
                            )
                        # Phase 34: Store perf snapshot for future outcome update
                        agent._last_self_mod_perf = (
                            engine.self_modifier.evaluate_recent_performance(agent)
                        )

        # Phase 5/34: Democratic rule proposals
        if engine.world.tick % 100 == 0:
            proposals: list[dict[str, Any]] = []
            for agent in engine.agents:
                if not agent.is_alive:
                    continue
                # Phase 34: Pass causal engine for causal rule proposals
                causal = getattr(engine, "causal_engine", None)
                prop = engine.self_modifier.propose_rule_change(
                    agent, engine.world.tick, causal_engine=causal
                )
                if prop:
                    proposals.append(prop)
            if proposals:
                passed = engine.self_modifier.vote_on_proposals(
                    proposals, [a for a in engine.agents if a.is_alive]
                )
                for p in passed:
                    lines.append(
                        f"vote_pass   -> rule '{p['proposal']}' by {p['proposer']} ({p['votes_for']} vs {p['votes_against']})"
                    )


class ReflectionPhase(SimulationPhase):
    def run(self, engine: SimulationEngine) -> List[str]:
        lines = []
        if (
            engine.config.enable_reflection
            and engine.world.tick % engine.config.reflection_interval == 0
        ):
            lines.extend(engine._run_reflections())

        # Phase 50+: Dreaming
        if hasattr(engine, "dream_engine") and getattr(engine.world, "is_night", False):
            for agent in engine.agents:
                if not agent.is_alive or agent.last_action != "rest":
                    continue
                dream_insight = engine.dream_engine.process_dreams(agent, engine)
                if dream_insight:
                    lines.append(f"dream       -> {agent.name:<8} | {dream_insight}")

        # Phase 50+ Tier 3: Collective Unconscious
        if (
            hasattr(engine, "dream_engine")
            and engine.world.tick % max(1, engine.config.day_length) == 0
        ):
            lines.extend(engine.dream_engine.process_collective_unconscious(engine))

        # Phase 52a: Emergent Grammar Pattern Discovery
        if engine.world.tick % max(1, engine.config.reflection_interval * 2) == 0:
            for agent in engine.agents:
                if not agent.is_alive or not getattr(agent, "emergent_grammar", None):
                    continue
                discovered_rules = agent.emergent_grammar.discover_patterns()
                for rule in discovered_rules:
                    lines.append(
                        f"grammar     -> {agent.name:<8} | discovered pattern: {rule.pattern_type} ('{rule.template}')"
                    )

        # Phase 1: Episodic -> Semantic consolidation
        if engine.world.tick % max(1, engine.config.reflection_interval // 2) == 0:
            for agent in engine.agents:
                if not agent.is_alive:
                    continue
                recent = engine.memory_store.recent_events_for_agent(
                    agent.agent_id, limit=20
                )
                new_facts = engine.memory_store.hierarchical.consolidate_for_agent(
                    agent.agent_id, recent, engine.world.tick
                )
                if new_facts:
                    for fact in new_facts:
                        lines.append(
                            f"semantic    -> {agent.name:<8} | learned: {fact.subject} {fact.predicate} {fact.object} ({fact.confidence:.2f})"
                        )

        # Phase 2: Action Invention — try to promote macro-actions
        if engine.world.tick % max(1, engine.config.reflection_interval) == 0:
            for agent in engine.agents:
                if not agent.is_alive:
                    continue
                if hasattr(engine, "action_invention"):
                    tracker = engine.action_invention.get_or_create(agent.agent_id)
                    macro = tracker.try_promote(engine.world.tick)
                    if macro:
                        agent.discovered_macros.append(macro.to_dict())
                        lines.append(
                            f"invent      -> {agent.name:<8} | discovered macro: {macro.name} ({'->'.join(macro.sequence)})"
                        )

        # Phase 4: Rebuild Social Network Graph
        if engine.world.tick % 20 == 0:
            if hasattr(engine, "social_network"):
                from village_sim.agents.social_network_builder import (
                    SocialNetworkBuilder,
                )

                SocialNetworkBuilder.rebuild(engine.agents, engine.social_network)
                # Add mate edges from gender engine
                if hasattr(engine, "gender_engine"):
                    for a1_id, a2_id, tick in engine.gender_engine.mate_edges:
                        if engine.social_network.get_edge(a1_id, a2_id) is None:
                            engine.social_network.add_edge(
                                a1_id,
                                a2_id,
                                edge_type="mate",
                                weight=0.8,
                                metadata={"tick": tick},
                            )
                pr = engine.social_network.compute_pagerank()
                communities = engine.social_network.detect_communities()
                if pr:
                    top_agent = max(pr.items(), key=lambda x: x[1])
                    lines.append(
                        f"social_net  -> top_reputation: {top_agent[0]} ({top_agent[1]:.3f}) communities={len(set(communities.values()))}"
                    )

        return lines
