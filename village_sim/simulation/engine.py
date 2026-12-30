from __future__ import annotations

from collections import defaultdict
import logging
import random
from collections.abc import Callable

from village_sim.rng import RngStreams
from village_sim.agents import AgentState, create_initial_agents
from village_sim.agents.social_network import SocialNetworkGraph
from village_sim.cognition import (
    BeliefRevisionEngine,
    DirectExperienceRuleInducer,
    DecisionContext,
    PatternReflector,
    UtilityDecisionEngine,
)
from village_sim.cognition.planner import HTNPlanner
from village_sim.cognition.norms import NormsEngine
from village_sim.cognition.meta_learning import MetaLearningEngine
from village_sim.cognition.curiosity import CuriosityEngine
from village_sim.cognition.experiment import ExperimentEngine
from village_sim.cognition.attention import AttentionEngine
from village_sim.cognition.working_memory import WorkingMemoryEngine
from village_sim.cognition.causal import CausalEngine
from village_sim.cognition.counterfactual import CounterfactualEngine
from village_sim.cognition.self_monitoring import SelfMonitoringEngine
from village_sim.cognition.analogical import AnalogyEngine
from village_sim.cognition.extended_world_model import ExtendedWorldModelManager
from village_sim.cognition.action_invention import AgentActionInvention
from village_sim.cognition.mbrl_planner import MBRLManager
from village_sim.cognition.checkpoint_manager import NeuralCheckpointManager
from village_sim.cognition.deep_meta_learning import DeepMetaLearningManager
from village_sim.cognition.neural_causal import NeuralCausalManager
from village_sim.cognition.goal_generation import GoalGeneratorManager
from village_sim.cognition.self_modification import SelfModifier
from village_sim.cognition.visual_perception import VisualPerceptionManager
from village_sim.cognition.continuous_actions import ContinuousActionManager
from village_sim.cognition.learned_tom import ToMManager
from village_sim.cognition.global_workspace import GlobalWorkspace
from village_sim.cognition.structural_analogy import StructuralAnalogyEngine
from village_sim.cognition.narrative_identity import NarrativeSelf
from village_sim.cognition.experiment_designer import ExperimentDesigner
from village_sim.cognition.meta_reasoner import MetaReasoner
from village_sim.cognition.phase7_tools import (
    KnowledgeBase,
    ToolExecutor,
    ProgramGenerator,
)
from village_sim.config import SimulationConfig
from village_sim.world.pathfinding import AStarPathfinder
from village_sim.memory import MemoryStore
from village_sim.simulation.events import GeneratedEvent, WorldEventOrchestrator
from village_sim.simulation.baselines import validate_controller
from village_sim.simulation.metrics import compute_metrics
from village_sim.simulation.run_stats import RunStats
from village_sim.simulation.scenarios import apply_scenario_setup
from village_sim.world.generator import build_procedural_world
from village_sim.simulation.action_handler import ActionHandler
from village_sim.world.grid import SpatialGrid
from village_sim.simulation.pipeline import (
    WorldEventPhase,
    PoliticalPhase,
    SocialSystemsPhase,
    AgentCognitionPhase,
    ReflectionPhase,
    CulturalUpheavalPhase,
)
from village_sim.cognition.myth import MythEngine
from village_sim.cognition.metacognition import MetacognitiveMonitor
from village_sim.cognition.cultural_evolution import (
    LanguageDrift,
    EmergentNormsEngine,
    RitualTransmission,
    CulturalRevolutionEngine,
)
from village_sim.cognition.coalition import CoalitionNegotiator
from village_sim.cognition.gender_dimorphism import GenderDimorphismEngine
from village_sim.cognition.dreaming import DreamEngine


class SimulationEngine:
    def __init__(
        self,
        config: SimulationConfig,
        reset: bool = False,
        village_id: str = "village_0",
    ) -> None:
        self.config = config
        self.village_id = village_id
        self.logger = logging.getLogger("genesys_kronos")
        self.rng = random.Random(config.seed)
        self.streams = RngStreams(config.seed)
        self.memory_store = MemoryStore(
            config.database_path, rng=self.streams.get("forgetting")
        )
        self.norms_engine = NormsEngine(self.memory_store)
        self.myth_engine = MythEngine(rng=self.rng)
        self.coalition_negotiator = CoalitionNegotiator()
        self.cultural_revolution = CulturalRevolutionEngine(rng=self.rng)

        # Pipeline initialization
        self.pipeline = [
            WorldEventPhase(),
            PoliticalPhase(),
            AgentCognitionPhase(),
            SocialSystemsPhase(),
            CulturalUpheavalPhase(),
            ReflectionPhase(),
        ]

        if reset:
            self.memory_store.reset()

        loaded_world = self.memory_store.load_world_state()
        loaded_agents = self.memory_store.load_agents()
        if loaded_world is not None and loaded_agents:
            self.world = loaded_world
            self.agents = loaded_agents
            self._hydrate_social_state()
            was_loaded = True
        else:
            self.world = build_procedural_world(config, self.rng)
            self.agents = create_initial_agents(
                self.world, config.starting_agents, self.rng
            )
            # Phase 10: Create voxel world if enabled
            if config.use_voxel_world:
                from village_sim.voxel import VoxelWorld
                from village_sim.cognition.voxel_embodiment import VoxelEmbodiment

                self.world.voxel_world = VoxelWorld(seed=config.voxel_seed)
                self.world.depth = config.voxel_depth
                # Spawn agents on terrain surface
                vox_emb = VoxelEmbodiment(self.world)
                for agent in self.agents:
                    agent.position = vox_emb.spawn_on_terrain(
                        agent.position.x, agent.position.z
                    )
            apply_scenario_setup(
                config.scenario_name, self.world, self.agents, self.rng
            )
            was_loaded = False

        self.run_stats = RunStats(self.agents)
        # Controller given to migrants; children take their parent's.
        self.newcomer_controller = "cognitive"
        self._agent_setups: list[Callable[[AgentState], None]] = []

        # Phase 20/22: Initialize per-agent cognitive extensions
        for agent in self.agents:
            if agent.metacognitive_monitor is None:
                agent.metacognitive_monitor = MetacognitiveMonitor()
            if agent.redstone_learner is None and self.world.voxel_world is not None:
                from village_sim.cognition.redstone_learner import RedstoneLearner

                agent.redstone_learner = RedstoneLearner()
            # Phase 39: Learned Theory of Mind
            if getattr(agent, "tom_manager", None) is None:
                agent.tom_manager = ToMManager(agent.agent_id)
            # Phase 42a: Narrative Identity
            if getattr(agent, "narrative_self", None) is None:
                agent.narrative_self = NarrativeSelf()
            # Phase 42b: Autonomous Experiment Design
            if getattr(agent, "experiment_designer", None) is None:
                agent.experiment_designer = ExperimentDesigner()
            # Phase 42c: Meta-Reasoning
            if getattr(agent, "meta_reasoner", None) is None:
                agent.meta_reasoner = MetaReasoner()
            # Phase 52a: Emergent Grammar
            if getattr(agent, "emergent_grammar", None) is None:
                from village_sim.cognition.grammar import EmergentGrammar

                agent.emergent_grammar = EmergentGrammar(self.rng)

        # Engines
        self.decision_engine = UtilityDecisionEngine()
        self.norms_engine = NormsEngine(self.memory_store)
        self.reflector = PatternReflector(
            lookback=config.reflection_lookback, day_length=config.day_length
        )
        self.belief_engine = BeliefRevisionEngine(self.memory_store, config, self.rng)
        self.rule_inducer = DirectExperienceRuleInducer(self.memory_store)
        self.event_orchestrator = WorldEventOrchestrator(config=config, rng=self.rng)
        # Level 8: Proto-AGI Engines
        self.meta_learning_engine = MetaLearningEngine(self.rng)
        self.curiosity_engine = CuriosityEngine(self.rng)
        # Level 9: Scientific Method
        self.experiment_engine = ExperimentEngine(
            self.rng, discover_chance=config.discover_chance
        )
        # Level 11: Advanced Cognition
        self.attention_engine = AttentionEngine()
        self.working_memory_engine = WorkingMemoryEngine()
        self.causal_engine = CausalEngine()
        self.counterfactual_engine = CounterfactualEngine(self.rng)
        self.self_monitoring_engine = SelfMonitoringEngine()
        self.analogy_engine = AnalogyEngine(self.streams.get("analogy"))
        # Phase 36: Extended World Model (replaces Neural Forward Model)
        self.forward_model_manager = ExtendedWorldModelManager()
        # Phase 3: Model-Based RL Planner
        self.mbrl_manager = MBRLManager()
        self.deep_meta_manager = DeepMetaLearningManager()
        self.neural_causal_manager = NeuralCausalManager()
        # Phase 5: Open-Ended Goal Generation & Self-Modification
        self.goal_generator_manager = GoalGeneratorManager()
        self.self_modifier = SelfModifier()
        # Phase 38: Emergent Concept Formation
        from village_sim.cognition.concept_formation import ConceptFormationEngine

        self.concept_formation_engine = ConceptFormationEngine()
        # Phase 40: Global Workspace
        self.global_workspace = GlobalWorkspace()
        # Phase 50+: Dreaming Engine
        self.dream_engine = DreamEngine(self.rng)
        # Phase 41: Structural Analogy
        self.structural_analogy_engine = StructuralAnalogyEngine()
        # Phase 6: Visual Perception & Continuous Actions
        self.visual_perception_manager = VisualPerceptionManager()
        self.continuous_action_manager = ContinuousActionManager()
        # Phase 7: Knowledge Base & Tool Use
        self.knowledge_base = KnowledgeBase()
        self.tool_executor = ToolExecutor(self.knowledge_base)
        self.program_generator = ProgramGenerator()
        # Neural checkpoint manager for persisting model weights
        from pathlib import Path

        self.checkpoint_manager = NeuralCheckpointManager(
            base_dir=Path(self.config.database_path).parent / "checkpoints"
        )

        # Phase 52d: Parallel Task Executor
        if self.config.enable_parallel_tasks:
            from village_sim.simulation.parallel import ParallelTaskExecutor

            self.parallel_executor = ParallelTaskExecutor.get_instance()
        else:
            self.parallel_executor = None
        # Phase 8.6: Equipment Manager
        from village_sim.cognition.tool_affordances import EquipmentManager

        self.equipment_manager = EquipmentManager()
        # Phase 10: Redstone Engine
        from village_sim.cognition.redstone_engine import RedstoneEngine

        self.redstone_engine = (
            RedstoneEngine(self.world.voxel_world)
            if self.world.voxel_world is not None
            else None
        )
        # Phase 16: Redstone Cooperation
        from village_sim.cognition.redstone_cooperation import RedstoneProjectManager

        self.redstone_project_manager = RedstoneProjectManager()
        # Phase 17: Adaptive Perception
        from village_sim.cognition.adaptive_perception import (
            OnlinePerceptionTrainer,
        )

        self.adaptive_perception_manager: dict[str, OnlinePerceptionTrainer] = {}
        # Phase 20: Metacognition & Cultural Evolution
        self.language_drift = LanguageDrift(self.rng)
        self.emergent_norms_engine = EmergentNormsEngine()
        self.ritual_transmission = RitualTransmission(self.rng)
        # Gender & Dimorphism
        self.gender_engine = GenderDimorphismEngine()
        # Phase 4: Social Network Graph
        self.social_network = SocialNetworkGraph()
        # Phase 2: Action Invention & Pathfinding
        self.action_invention = AgentActionInvention()
        self.pathfinder = AStarPathfinder(self.world)
        self.planner = HTNPlanner(
            self.world,
            self.experiment_engine,
            causal_engine=self.causal_engine,
            counterfactual_engine=self.counterfactual_engine,
            norms_engine=self.norms_engine,
            emergent_norms_engine=self.emergent_norms_engine,
            neural_causal_manager=self.neural_causal_manager,
            forward_model_manager=self.forward_model_manager,
            concept_formation_engine=self.concept_formation_engine,
            global_workspace=self.global_workspace,
        )

        self.agent_grid = SpatialGrid[AgentState]()
        self.agent_map: dict[str, AgentState] = {}
        self._update_agent_grid()

        self.action_handler = ActionHandler(
            world=self.world,
            memory_store=self.memory_store,
            belief_engine=self.belief_engine,
            config=self.config,
            rng=self.rng,
            agents=self.agents,
            agent_grid=self.agent_grid,
            experiment_engine=self.experiment_engine,
            pathfinder=self.pathfinder,
            emergent_norms_engine=self.emergent_norms_engine,
            gender_engine=self.gender_engine,
            on_agent_joined=self._set_up_newcomer,
        )

        # Phase 20-22: Restore engine-level cognitive state (deferred until all
        # components are initialised so that hasattr guards succeed).
        if was_loaded:
            cognitive_state = self.memory_store.load_engine_cognitive_state()
            if cognitive_state:
                if "run_stats" in cognitive_state:
                    self.run_stats.load_state_dict(cognitive_state["run_stats"])
                self.newcomer_controller = cognitive_state.get(
                    "newcomer_controller", "cognitive"
                )
                if "language_drift" in cognitive_state and hasattr(
                    self, "language_drift"
                ):
                    self.language_drift.load_state_dict(
                        cognitive_state["language_drift"]
                    )
                if "emergent_norms_engine" in cognitive_state and hasattr(
                    self, "emergent_norms_engine"
                ):
                    self.emergent_norms_engine.load_state_dict(
                        cognitive_state["emergent_norms_engine"]
                    )
                if "ritual_transmission" in cognitive_state and hasattr(
                    self, "ritual_transmission"
                ):
                    self.ritual_transmission.load_state_dict(
                        cognitive_state["ritual_transmission"]
                    )
                if "redstone_project_manager" in cognitive_state and hasattr(
                    self, "redstone_project_manager"
                ):
                    self.redstone_project_manager.load_state_dict(
                        cognitive_state["redstone_project_manager"]
                    )
                if "dream_engine" in cognitive_state and hasattr(
                    self, "dream_engine"
                ):
                    self.dream_engine.load_state_dict(
                        cognitive_state["dream_engine"]
                    )
            # Restore neural weights from disk checkpoints
            for agent in self.agents:
                states = self.checkpoint_manager.load(agent.agent_id)
                if not states:
                    continue
                if "forward_model" in states:
                    fm = self.forward_model_manager.get_or_create(
                        agent.agent_id, seed=self.streams.seed_for(agent.agent_id)
                    )
                    try:
                        fm.load_state_dict(states["forward_model"])
                    except Exception:
                        pass
                if "mbrl" in states:
                    fm = self.forward_model_manager.get_or_create(
                        agent.agent_id, seed=self.streams.seed_for(agent.agent_id)
                    )
                    mbrl = self.mbrl_manager.get_or_create(
                        agent.agent_id,
                        forward_model=fm,
                        seed=self.streams.seed_for(agent.agent_id),
                    )
                    try:
                        mbrl.load_state_dict(states["mbrl"])
                    except Exception:
                        pass

        if not was_loaded:
            self._inject_genesis_lore()
            self._seed_social_state()
            self._persist_state()

        # Phase 52b: Federation registration
        if self.config.federation_enabled:
            from village_sim.simulation.federation import FederationBus

            self.federation = FederationBus.get_instance()
            self.federation.register_village(self.village_id, self)
        else:
            self.federation = None

    def run(self, ticks: int) -> None:
        for _ in range(ticks):
            for line in self.step():
                self.logger.info(line)

    def set_controller(self, controller_type: str) -> None:
        """Put the whole village, and everyone who joins later, under one controller."""
        validate_controller(controller_type)
        self.newcomer_controller = controller_type
        for agent in self.agents:
            agent.controller_type = controller_type

    def for_every_agent(self, setup: Callable[[AgentState], None]) -> None:
        """Apply ``setup`` to each agent now and to each agent that joins later.

        An experiment that changes agents must use this. Changing only the
        founders leaves children and migrants on the default settings, and they
        end up scored under a condition they do not follow.
        """
        self._agent_setups.append(setup)
        for agent in self.agents:
            setup(agent)

    def _set_up_newcomer(self, agent: AgentState) -> None:
        for setup in self._agent_setups:
            setup(agent)

    def step(self) -> list[str]:
        self.run_stats.begin_tick(self)
        self.world.advance_tick()
        self._update_agent_grid()

        if self.world.tick > 0 and self.world.tick % 100 == 0:
            self._track_epoch()

        lines = [
            f"=== Tick {self.world.tick:03d} | Hour {self.world.hour_of_day:02d} | {'night' if self.world.is_night else 'day'} ==="
        ]

        with self.memory_store.batch():
            for phase in self.pipeline:
                phase_lines = phase.run(self)
                if phase_lines:
                    lines.extend(phase_lines)

            # Phase 10: Redstone simulation
            if self.redstone_engine is not None:
                prev_power = dict(self.redstone_engine._prev_power)
                rs_lines = self.redstone_engine.tick()
                if rs_lines:
                    lines.extend(rs_lines)
                # Phase 16: Feed observations to agent redstone learners
                curr_power = dict(self.redstone_engine._power)
                block_types = {
                    pos: self.world.voxel_world.get_block(pos.x, pos.y, pos.z)
                    for pos in set(curr_power.keys()) | set(prev_power.keys())
                }
                for agent in self.agents:
                    if agent.is_alive and agent.redstone_learner is not None:
                        discoveries = agent.redstone_learner.observe_tick(
                            prev_power, curr_power, block_types
                        )
                        for d in discoveries:
                            lines.append(f"rs_learn    -> {agent.name:<8} | {d}")

            # Emergency Population Recovery
            if self.world.tick > 0 and self.world.tick % 20 == 0:
                recovery_lines = self._handle_population_collapse()
                if recovery_lines:
                    lines.extend(recovery_lines)

            self.run_stats.end_tick(self)

            # Phase 26: Checkpointing — only persist every N ticks
            if (
                self.config.persist_interval <= 1
                or self.world.tick % self.config.persist_interval == 0
            ):
                self._persist_state()

        return lines

    def _handle_population_collapse(self) -> list[str]:
        """Prevents 'Death Spiral' by introducing migrants if population is too low."""
        alive_count = len([a for a in self.agents if a.is_alive])
        if alive_count >= 3:
            return []

        self.logger.warning(
            f"system      -> Population collapse detected ({alive_count} agents). Attracting migrants..."
        )

        # Spawn 2-3 new agents
        migrant_count = self.rng.randint(2, 3)
        new_agents = create_initial_agents(self.world, migrant_count, self.rng)

        lines = []
        for agent in new_agents:
            # Adjust ID to avoid collisions and mark as migrant
            agent.agent_id = f"migrant_{self.world.tick}_{agent.agent_id}"
            agent.name = f"{agent.name} (Migrant)"
            agent.last_action = "migrated"
            agent.controller_type = self.newcomer_controller
            self._set_up_newcomer(agent)

            # Migrants arrive with some basic supplies
            agent.inventory["food"] = 15
            agent.inventory["coins"] = 10

            self.agents.append(agent)
            lines.append(f"immigration -> {agent.name:<8} has arrived in the village.")

            # Record in history
            self.memory_store.record_history_event(
                self.world.tick,
                "immigration",
                f"{agent.name} arrived to save the dying village.",
                0.9,
            )

        return lines

    def metrics_summary(self):
        return compute_metrics(self)

    def _track_epoch(self) -> None:
        metrics = self.metrics_summary()
        epoch_name = None
        if metrics.survival_rate > 0.9 and metrics.stability_score > 0.8:
            epoch_name = "Golden Age of Stability"
        elif metrics.conflict_rate > 0.3:
            epoch_name = "Era of Social Turmoil"

        if epoch_name:
            self.memory_store.record_history_event(
                self.world.tick,
                "epoch_start",
                f"The village enters the {epoch_name}.",
                0.8,
            )

    def _build_context(self, agent: AgentState) -> DecisionContext:
        current_location = self.world.location_key_at(agent.position)
        recent_events = self.memory_store.recent_relevant_events(
            agent.agent_id, current_location, limit=6
        )
        nearby_agents = [
            other
            for other in self.agent_grid.query_radius(agent.position, radius=3)
            if other.agent_id != agent.agent_id
        ]
        beliefs = self.memory_store.load_beliefs(agent.agent_id)
        rules = self.memory_store.list_rules(agent.agent_id, limit=8)
        nearby_stimuli = self.world.nearby_stimuli(agent.position, radius=5)
        return DecisionContext(
            config=self.config,
            world=self.world,
            current_location=current_location,
            nearby_agents=nearby_agents,
            recent_events=recent_events,
            nearby_stimuli=nearby_stimuli,
            beliefs=beliefs,
            rules=rules,
        )

    def _update_agent_grid(self) -> None:
        self.agent_grid.clear()
        self.agent_map = {}
        for agent in self.agents:
            if agent.is_alive:
                self.agent_grid.add(agent.position, agent)
            self.agent_map[agent.agent_id] = agent

    def _apply_world_events(self, events: list[GeneratedEvent]) -> list[str]:
        lines = []
        from village_sim.memory.models import MemoryEvent

        for event in events:
            lines.append(f"world event  -> {event.event_type:<14} | {event.summary}")
            self.memory_store.record_event(
                MemoryEvent(
                    tick=self.world.tick,
                    location=event.location_key,
                    agents_involved=event.involved_agents,
                    event_type=event.event_type,
                    emotional_intensity=event.intensity,
                    summary=event.summary,
                    metadata=event.metadata,
                )
            )
        return lines

    def _run_reflections(self) -> list[str]:
        from village_sim.simulation.coefficients import COEFFICIENTS
        from village_sim.simulation.constants import _clamp

        lines: list[str] = []
        for agent in self.agents:
            if not agent.is_alive:
                continue
            result = self.reflector.reflect(
                agent_id=agent.agent_id,
                memory_store=self.memory_store,
                current_tick=self.world.tick,
                belief_engine=self.belief_engine,
                agent_state=agent,
                world_state=self.world,
                agents=self.agents,
            )
            if (
                result.summary != "no recent events to reflect on"
                and result.summary != "too little experience to reflect"
            ):
                lines.append(f"reflect     -> {agent.name:<8} | {result.summary}")

            # Phase 3: Ego Identity Dissonance
            if agent.ego_identity.get("core") == "survivor" and agent.hunger > 0.8:
                agent.cognitive_dissonance = _clamp(agent.cognitive_dissonance + 0.1)
            elif (
                agent.ego_identity.get("core") == "provider"
                and agent.inventory.get("food", 0) < 5
            ):
                agent.cognitive_dissonance = _clamp(agent.cognitive_dissonance + 0.1)
            elif (
                agent.ego_identity.get("core") == "wealthy"
                and sum(agent.inventory.values()) < 10
            ):
                agent.cognitive_dissonance = _clamp(agent.cognitive_dissonance + 0.1)
            else:
                agent.cognitive_dissonance = _clamp(agent.cognitive_dissonance - 0.05)

            if (
                agent.cognitive_dissonance
                > COEFFICIENTS["emotional"].DISSONANCE_THRESHOLD
            ):
                agent.update_emotions(
                    anger_delta=COEFFICIENTS["emotional"].ANGER_ON_DISSONANCE,
                    fear_delta=0.10,
                )
                lines.append(
                    f"ego_crash   -> {agent.name:<8} | experiencing severe cognitive dissonance!"
                )
                from village_sim.memory import MemoryEvent

                self.memory_store.record_event(
                    MemoryEvent(
                        tick=self.world.tick,
                        location=self.world.location_key_at(agent.position)
                        or agent.home_key,
                        agents_involved=[agent.agent_id],
                        event_type="ego_crash",
                        emotional_intensity=0.8,
                        summary=f"{agent.name} is suffering from severe cognitive dissonance between their ego and reality.",
                        metadata={
                            "ego_core": agent.ego_identity.get("core"),
                            "dissonance": agent.cognitive_dissonance,
                        },
                    )
                )

            induction = self.rule_inducer.process_agent(
                agent,
                current_tick=self.world.tick,
                lookback=self.config.reflection_lookback,
            )
            for rule in induction.promoted_rules[:2]:
                lines.append(
                    f"induce      -> {agent.name:<8} | {rule.rule_text} | origin={rule.origin_type} | status={rule.status}"
                )
        return lines

    def _audit_all_sources(self) -> None:
        """Nuclear Audit: Directly checks all rumors against world reality."""
        from village_sim.memory.models import BELIEF_SOURCE_RUMOR
        from village_sim.simulation.constants import _clamp

        agent_map = {a.agent_id: a for a in self.agents}

        for agent in self.agents:
            beliefs = self.memory_store.list_beliefs(
                agent.agent_id, source_type=BELIEF_SOURCE_RUMOR
            )
            for b in beliefs:
                if b.source_agent_id:
                    source_id = b.source_agent_id
                    if source_id not in agent.mental_models:
                        agent.mental_models[source_id] = {"perceived_reliability": 0.5}

                    mm = agent.mental_models[source_id]
                    current_rel = mm.get("perceived_reliability", 0.5)

                    actual_object = None
                    if b.subject in self.world.resource_levels:
                        level = self.world.resource_levels[b.subject]
                        actual_object = "abundance" if level > 0.5 else "scarcity"
                    elif b.subject in agent_map:
                        target_a = agent_map[b.subject]
                        loc_key = (
                            self.world.location_key_at(target_a.position)
                            or target_a.home_key
                        )
                        actual_object = loc_key

                    if actual_object:
                        if b.object == actual_object:
                            mm["perceived_reliability"] = _clamp(current_rel + 0.05)
                        else:
                            mm["perceived_reliability"] = _clamp(current_rel - 0.10)
                            # print(f"[NUCLEAR AUDIT] {agent.name} caught {source_id} lying about {b.subject}! New Rel: {mm['perceived_reliability']:.2f}")

    def _force_social_interactions(self) -> None:
        """Forces agents in the same location to exchange rumors every tick."""
        loc_groups = defaultdict(list)
        for agent in self.agents:
            if not agent.is_alive:
                continue
            loc = self.world.location_key_at(agent.position)
            if loc:
                loc_groups[loc].append(agent)

        for loc, agents in loc_groups.items():
            if len(agents) < 2:
                continue
            self.rng.shuffle(agents)
            for i in range(0, len(agents) - 1, 2):
                if i + 1 >= len(agents):
                    break
                a1, a2 = agents[i], agents[i + 1]
                self.action_handler._exchange_rumors(a1, a2)
            if len(agents) % 2 == 1 and len(agents) > 2:
                self.action_handler._exchange_rumors(agents[-1], agents[0])

    def _inject_genesis_lore(self) -> None:
        """Seeds the initial agents with 'The Book of Genesis' beliefs (Level 7)."""
        genesis_lore = [
            ("violence", "causes", "damnation"),
            ("sharing", "is", "divine"),
            ("hoarding", "is", "sin"),
            ("nature", "is", "sacred"),
            ("community", "brings", "stability"),
        ]
        for agent in self.agents:
            for s, p, o in genesis_lore:
                self.belief_engine.observe(
                    agent=agent,
                    subject=s,
                    predicate=p,
                    object_value=o,
                    confidence=1.0,  # Divine certainty
                    current_tick=0,
                )
        self.logger.info("system      -> Genesis Lore injected into initial agents.")

        # Phase 7: Seed Knowledge Base
        if hasattr(self, "knowledge_base"):
            self.knowledge_base.add("survival", "field produces food when gathered")
            self.knowledge_base.add("survival", "forest contains wood and herbs")
            self.knowledge_base.add("survival", "well provides water for drinking")
            self.knowledge_base.add(
                "survival", "tavern restores energy and social bonds"
            )
            self.knowledge_base.add("crafting", "wood and stone combine into tools")
            self.knowledge_base.add("social", "sharing resources builds trust")
            self.knowledge_base.add("danger", "quarry edges are dangerous terrain")
            self.knowledge_base.add(
                "danger", "nighttime increases fear and reduces visibility"
            )

    def _elect_leader(self) -> list[str]:
        """Elects the oldest living agent as the Elder (Level 8)."""
        alive_agents = [a for a in self.agents if a.is_alive]
        if not alive_agents:
            return []

        oldest = max(alive_agents, key=lambda a: a.age)
        lines = []

        # If the leader changed
        current_leader = next((a for a in alive_agents if a.role == "elder"), None)
        if not current_leader or current_leader.agent_id != oldest.agent_id:
            if current_leader:
                current_leader.role = "balanced"  # Resigns
            oldest.role = "elder"
            lines.append(
                f"politics    -> {oldest.name:<8} has been recognized as the Village Elder."
            )
            self.memory_store.record_history_event(
                self.world.tick, "politics", f"{oldest.name} is now the Elder.", 0.8
            )

        # Guard recruitment: Power seekers become guards
        for agent in alive_agents:
            if agent.agent_id != oldest.agent_id:
                if agent.ambition == "power" and agent.role != "guard":
                    agent.role = "guard"
                    lines.append(
                        f"politics    -> {agent.name:<8} has been appointed as a Village Guard."
                    )
                elif agent.ambition != "power" and agent.role == "guard":
                    agent.role = "balanced"  # Resign if no longer ambitious for power

        return lines

    def _persist_state(self) -> None:
        self.memory_store.save_world_state(self.world)
        self.memory_store.save_agents(self.agents)
        # Phase 20-22: Persist engine-level cognitive state
        cognitive_payload = {
            "run_stats": self.run_stats.state_dict(),
            "newcomer_controller": self.newcomer_controller,
        }
        if hasattr(self, "language_drift"):
            cognitive_payload["language_drift"] = self.language_drift.state_dict()
        if hasattr(self, "emergent_norms_engine"):
            cognitive_payload["emergent_norms_engine"] = (
                self.emergent_norms_engine.state_dict()
            )
        if hasattr(self, "ritual_transmission"):
            cognitive_payload["ritual_transmission"] = (
                self.ritual_transmission.state_dict()
            )
        if hasattr(self, "redstone_project_manager"):
            cognitive_payload["redstone_project_manager"] = (
                self.redstone_project_manager.state_dict()
            )
        if hasattr(self, "dream_engine"):
            cognitive_payload["dream_engine"] = self.dream_engine.state_dict()
        if cognitive_payload:
            self.memory_store.save_engine_cognitive_state(cognitive_payload)
        # Persist neural weights for all alive agents
        if hasattr(self, "checkpoint_manager"):
            for agent in self.agents:
                if not agent.is_alive:
                    continue
                fm = (
                    self.forward_model_manager.get_or_create(
                        agent.agent_id, seed=self.streams.seed_for(agent.agent_id)
                    )
                    if hasattr(self, "forward_model_manager")
                    else None
                )
                mbrl = (
                    self.mbrl_manager.get_or_create(
                        agent.agent_id,
                        forward_model=fm,
                        seed=self.streams.seed_for(agent.agent_id),
                    )
                    if hasattr(self, "mbrl_manager") and fm is not None
                    else None
                )
                # Adaptive VoxelCNN trainer
                avc = None
                if (
                    hasattr(self, "adaptive_perception_manager")
                    and agent.agent_id in self.adaptive_perception_manager
                ):
                    entry = self.adaptive_perception_manager[agent.agent_id]
                    avc = entry.get("trainer") if isinstance(entry, dict) else None

                if getattr(self, "parallel_executor", None):
                    self.parallel_executor.submit_task(
                        self.checkpoint_manager.save,
                        agent.agent_id,
                        forward_model=fm,
                        mbrl=mbrl,
                        adaptive_voxel_cnn=avc.model if avc else None,
                    )
                else:
                    self.checkpoint_manager.save(
                        agent.agent_id,
                        forward_model=fm,
                        mbrl=mbrl,
                        adaptive_voxel_cnn=avc.model if avc else None,
                    )

    def _hydrate_social_state(self) -> None:
        for agent in self.agents:
            relationships = self.memory_store.load_relationships(agent.agent_id)
            for rel in relationships.values():
                agent.trust[rel.target_id] = rel.trust
                agent.familiarity[rel.target_id] = rel.familiarity
                agent.resentment[rel.target_id] = rel.resentment
                agent.attachment[rel.target_id] = rel.attachment

    def _seed_social_state(self) -> None:
        for agent in self.agents:
            for target_id in agent.trust:
                self.memory_store.upsert_relationship(
                    agent_id=agent.agent_id,
                    target_id=target_id,
                    trust=agent.trust_of(target_id),
                    familiarity=agent.familiarity_of(target_id),
                    resentment=agent.resentment_of(target_id),
                    attachment=agent.attachment_of(target_id),
                    updated_tick=0,
                )

    def close(self) -> None:
        self._persist_state()
        self.memory_store.connection.close()
        if hasattr(self, "forward_model_manager"):
            self.forward_model_manager._models.clear()
        if hasattr(self, "mbrl_manager"):
            self.mbrl_manager._planners.clear()
