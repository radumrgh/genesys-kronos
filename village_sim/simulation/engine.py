from __future__ import annotations

import logging
import random
from collections import defaultdict
from collections.abc import Callable
from typing import Any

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
from village_sim.cognition.metacognition import RETIRED_CONTROLLERS
from village_sim.cognition.planner import HTNPlanner
from village_sim.cognition.norms import NormsEngine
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
from village_sim.cognition.goal_generation import GoalGeneratorManager
from village_sim.cognition.self_modification import SelfModifier
from village_sim.cognition.global_workspace import GlobalWorkspace
from village_sim.cognition.structural_analogy import StructuralAnalogyEngine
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
from village_sim.simulation.checkpoint import code_version, dump_state, load_state
from village_sim.simulation.population import Population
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
    ) -> None:
        self.config = config
        self.logger = logging.getLogger("genesys_kronos")
        self.memory_store = MemoryStore(config.database_path)
        self._tick_unfinished = False
        self._agent_setups: list[Callable[[AgentState], None]] = []
        if reset:
            self.memory_store.reset()
        saved_scenario = self.memory_store.load_scenario()
        if saved_scenario not in (None, config.scenario_name):
            self.logger.warning(
                "system      -> this village ran scenario %s and goes on with the settings of %s",
                saved_scenario,
                config.scenario_name,
            )
        if not self._resume():
            self._build()

    def _resume(self) -> bool:
        """Go on exactly where the village was saved, if this code saved it."""
        saved = self.memory_store.load_checkpoint()
        if saved is None:
            return False
        tick, code, payload = saved
        if code != code_version():
            self.logger.warning(
                "system      -> tick %d was saved by another version of the code: people, "
                "places and statistics are kept, but learned state and random streams start anew",
                tick,
            )
            return False
        self.__dict__.update(load_state(payload, self._outside_checkpoint()))
        return True

    def _outside_checkpoint(self) -> dict[str, Any]:
        """What belongs to this process or this run and not to the village."""
        return {
            "engine": self,
            "config": self.config,
            "logger": self.logger,
            "memory_store": self.memory_store,
            "_agent_setups": self._agent_setups,
        }

    def _build(self) -> None:
        """Assemble a village around new people, or around those of an older save."""
        config = self.config
        self.rng = random.Random(config.seed)
        self.streams = RngStreams(config.seed)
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

        loaded_world = self.memory_store.load_world_state()
        loaded_agents = self.memory_store.load_agents()
        if loaded_world is not None and loaded_agents:
            self.world = loaded_world
            agents = loaded_agents
            was_loaded = True
        else:
            self.memory_store.reset()  # left over from a village that was never saved
            self.world = build_procedural_world(config, self.rng)
            agents = create_initial_agents(
                self.world, config.starting_agents, self.rng
            )
            apply_scenario_setup(config.scenario_name, self.world, agents, self.rng)
            was_loaded = False

        self.agent_grid: SpatialGrid[AgentState] = SpatialGrid()
        self.population = Population(
            self.world, self.memory_store, self.streams, self.agent_grid, self._agent_setups
        )
        for agent in agents:
            self.population.add(agent)
        self.agents = self.population.agents
        self.run_stats = RunStats(self.agents)
        # Controller given to migrants; children take their parent's.
        self.newcomer_controller = "cognitive"
        if was_loaded:
            controller, stats = self.memory_store.load_controller_and_stats()
            if controller is not None and controller not in RETIRED_CONTROLLERS:
                self.newcomer_controller = controller
            if stats is not None:
                self.run_stats.load_state_dict(stats)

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
            emergent_norms_engine=self.emergent_norms_engine,
            concept_formation_engine=self.concept_formation_engine,
            global_workspace=self.global_workspace,
        )

        self.agent_map: dict[str, AgentState] = {}
        self._update_agent_grid()

        self.action_handler = ActionHandler(
            world=self.world,
            memory_store=self.memory_store,
            belief_engine=self.belief_engine,
            config=self.config,
            rng=self.rng,
            population=self.population,
            experiment_engine=self.experiment_engine,
            pathfinder=self.pathfinder,
            emergent_norms_engine=self.emergent_norms_engine,
            gender_engine=self.gender_engine,
        )

        if not was_loaded:
            self._inject_genesis_lore()
            self._seed_social_state()
            if config.persist_interval:
                self.save()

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
        end up scored under a condition they do not follow. Setups are not saved
        with the village: apply them again after reopening one.
        """
        self._agent_setups.append(setup)
        for agent in self.agents:
            setup(agent)

    def step(self) -> list[str]:
        """Advance one tick.

        If that fails, people and places are left half updated. The village then
        refuses to go on or to be saved; open it again to go on from its last save.
        """
        self._refuse_after_a_cut_short_tick()
        self._tick_unfinished = True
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

            # Emergency Population Recovery
            if self.world.tick > 0 and self.world.tick % 20 == 0:
                recovery_lines = self._handle_population_collapse()
                if recovery_lines:
                    lines.extend(recovery_lines)

        self.run_stats.end_tick(self)
        self._tick_unfinished = False
        interval = self.config.persist_interval
        if interval and self.world.tick % interval == 0:
            self.save()

        return lines

    def _refuse_after_a_cut_short_tick(self) -> None:
        if self._tick_unfinished:
            raise RuntimeError(
                f"tick {self.world.tick} was cut short and left the village half updated; "
                "close it and open it again to go on from its last save"
            )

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
        new_agents = create_initial_agents(
            self.world,
            migrant_count,
            self.rng,
            id_prefix=f"migrant_{self.world.tick}_",
        )

        lines = []
        for agent in new_agents:
            agent.name = f"{agent.name} (Migrant)"
            agent.last_action = "migrated"

            # Migrants arrive with some basic supplies
            agent.inventory["food"] = 15
            agent.inventory["coins"] = 10

            self.population.add(agent, controller=self.newcomer_controller)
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
            if not agent.is_alive:
                continue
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

    def _elect_leader(self) -> list[str]:
        """Makes the oldest agent who is fit to lead the Elder (Level 8)."""
        alive_agents = [a for a in self.agents if a.is_alive]
        candidates = [a for a in alive_agents if a.is_fit_to_lead()]
        if not candidates:
            return []

        oldest = max(candidates, key=lambda a: a.age)
        lines = []

        # If the leader changed
        for agent in alive_agents:
            if agent.role == "elder" and agent is not oldest:
                agent.role = "balanced"  # Resigns
        if oldest.role != "elder":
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

    def save(self) -> None:
        """Make everything up to this tick durable, as one transaction."""
        self._refuse_after_a_cut_short_tick()
        outside = self._outside_checkpoint()
        state = {name: value for name, value in vars(self).items() if name not in outside}
        with self.memory_store.batch():
            self.memory_store.save_world_state(self.world)
            self.memory_store.save_agents(self.agents)
            self.memory_store.save_village(
                self.config.scenario_name, self.newcomer_controller, self.run_stats.state_dict()
            )
            self.memory_store.save_checkpoint(
                self.world.tick, code_version(), dump_state(state, outside)
            )
        self.memory_store.commit()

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
        """Save and let go of the file; closing twice does nothing.

        A tick that an error or Ctrl+C cut short leaves people half updated, so
        then, as when saving fails, the file keeps the last good save.
        """
        if self.memory_store.is_closed:
            return
        keep = not self.config.persist_interval  # never saved, but the events stay
        try:
            if self._tick_unfinished and not keep:
                self.logger.warning(
                    "system      -> tick %d was cut short: the village stays as it was last saved",
                    self.world.tick,
                )
            elif not keep:
                self.save()
                keep = True
        finally:
            self.memory_store.close(keep=keep)
