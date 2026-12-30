from __future__ import annotations

import shutil
from dataclasses import replace
import unittest
import uuid
from pathlib import Path
import random

from village_sim.agents.models import AgentState, Goal
from village_sim.cognition.belief_revision import BeliefRevisionEngine
from village_sim.cognition.curiosity import CuriosityEngine
from village_sim.cognition.patterns.base import ReflectionContext
from village_sim.cognition.patterns.danger_patterns import FalseAlarmPattern, NightDangerPattern
from village_sim.cognition.patterns.meta_patterns import RuleFailurePattern
from village_sim.cognition.patterns.resource_patterns import ResourceLoopPattern
from village_sim.cognition.planner import HTNPlanner
from village_sim.cognition.rule_engine import ActionRuleEngine
from village_sim.cognition.rule_induction import DirectExperienceRuleInducer
from village_sim.cognition.utility import ActionProposal, DecisionContext, UtilityDecisionEngine
from village_sim.config import SimulationConfig
from village_sim.memory.models import BeliefRecord, MemoryEvent
from village_sim.memory.store import MemoryStore
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.scenarios import apply_scenario_setup
from village_sim.simulation.pipeline import AgentCognitionPhase
from village_sim.world import build_default_world
from village_sim.world.models import GridPosition, WorldStimulus


def make_agent(agent_id: str = "agent_0", role: str = "balanced") -> AgentState:
    return AgentState(
        agent_id=agent_id,
        name="Test",
        home_key="house_0",
        role=role,
        position=GridPosition(x=5, y=5),
        energy=0.7,
        hunger=0.7,
        fatigue=0.3,
        fear=0.2,
        curiosity=0.6,
        calm=0.6,
    )


class V4Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path("data/test_runs") / f"test_{uuid.uuid4().hex}"
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.temp_dir / "test.db"
        self.memory_store = MemoryStore(self.db_path)
        self.config = SimulationConfig(database_path=self.db_path)
        self.world = build_default_world(self.config)

    def tearDown(self) -> None:
        self.memory_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_direct_experience_rule_induction(self) -> None:
        agent = make_agent()
        inducer = DirectExperienceRuleInducer(self.memory_store, support_threshold=3)
        for tick in range(1, 5):
            self.memory_store.record_event(
                MemoryEvent(
                    tick=tick,
                    location="field",
                    agents_involved=[agent.agent_id],
                    event_type="action_eat",
                    emotional_intensity=0.8,
                    summary="test eat success",
                    metadata={
                        "state_before": {"hunger": 0.82, "fatigue": 0.2, "energy": 0.5, "fear": 0.2, "calm": 0.4},
                        "state_after": {"hunger": 0.30, "fatigue": 0.22, "energy": 0.6, "fear": 0.18, "calm": 0.46},
                        "outcome_score": 0.42,
                    },
                )
            )

        result = inducer.process_agent(agent, current_tick=5, lookback=12)
        promoted_texts = {rule.rule_text for rule in result.promoted_rules}
        self.assertIn("prefer eat at field when hungry", promoted_texts)
        candidates = self.memory_store.list_rule_candidates(agent.agent_id)
        self.assertTrue(any(candidate.candidate_key == "eat_success:field" for candidate in candidates))

    def test_gather_success_induces_active_location_rule(self) -> None:
        agent = make_agent()
        inducer = DirectExperienceRuleInducer(self.memory_store, support_threshold=3)
        for tick in range(1, 4):
            self.memory_store.record_event(
                MemoryEvent(
                    tick=tick,
                    location="field",
                    agents_involved=[agent.agent_id],
                    event_type="action_gather",
                    emotional_intensity=0.4,
                    summary="test gather success",
                    metadata={
                        "resource_type": "food",
                        "amount": 3,
                        "state_before": {
                            "hunger": 0.84,
                            "fatigue": 0.2,
                            "energy": 0.6,
                            "fear": 0.1,
                            "calm": 0.5,
                        },
                        "state_after": {
                            "hunger": 0.84,
                            "fatigue": 0.32,
                            "energy": 0.52,
                            "fear": 0.1,
                            "calm": 0.5,
                        },
                        "outcome_score": -0.2,
                    },
                )
            )

        result = inducer.process_agent(agent, current_tick=5, lookback=6)
        induced_rule = next(
            (
                rule
                for rule in result.promoted_rules
                if rule.rule_text == "prefer gather at field for food"
            ),
            None,
        )
        self.assertIsNotNone(induced_rule)
        self.assertEqual(induced_rule.status, "active")

        agent.hunger = 0.86
        proposal = ActionProposal(
            action_type="move",
            reason="test",
            predicted_outcome="test",
            target_location="field",
        )
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="well",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={},
            rules=[induced_rule],
        )
        evaluation = ActionRuleEngine().evaluate(agent, context, proposal)
        self.assertGreater(evaluation.total_modifier, 0.0)
        self.assertIn(induced_rule.rule_text, evaluation.applied_rules)

    def test_false_alarm_rule_induction_creates_active_avoid_investigate_rule(self) -> None:
        agent = make_agent()
        inducer = DirectExperienceRuleInducer(self.memory_store, support_threshold=3)
        for tick in range(1, 4):
            self.memory_store.record_event(
                MemoryEvent(
                    tick=tick,
                    location="forest",
                    agents_involved=[agent.agent_id],
                    event_type="action_investigate",
                    emotional_intensity=0.5,
                    summary="false alarm in forest",
                    metadata={
                        "stimulus_type": None,
                        "missed": False,
                        "observation_beliefs": ["forest is safe"],
                        "state_before": {
                            "hunger": 0.4,
                            "fatigue": 0.25,
                            "energy": 0.7,
                            "fear": 0.2,
                            "calm": 0.5,
                        },
                        "state_after": {
                            "hunger": 0.4,
                            "fatigue": 0.25,
                            "energy": 0.7,
                            "fear": 0.2,
                            "calm": 0.5,
                        },
                        "context_tags": {"is_night": True},
                        "outcome_score": -0.05,
                    },
                )
            )

        result = inducer.process_agent(agent, current_tick=5, lookback=6)
        induced_rule = next(
            (
                rule
                for rule in result.promoted_rules
                if rule.rule_text == "avoid investigate at forest at night"
            ),
            None,
        )
        self.assertIsNotNone(induced_rule)
        self.assertEqual(induced_rule.status, "active")

        self.world.tick = 20
        proposal = ActionProposal(
            action_type="investigate",
            reason="test",
            predicted_outcome="test",
        )
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="forest",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={},
            rules=[induced_rule],
        )
        evaluation = ActionRuleEngine().evaluate(agent, context, proposal)
        self.assertLess(evaluation.total_modifier, 0.0)
        self.assertIn(induced_rule.rule_text, evaluation.applied_rules)

    def test_high_yield_gather_event_can_fast_track_location_rule(self) -> None:
        agent = make_agent()
        inducer = DirectExperienceRuleInducer(self.memory_store, support_threshold=3)
        self.memory_store.record_event(
            MemoryEvent(
                tick=1,
                location="field",
                agents_involved=[agent.agent_id],
                event_type="action_gather",
                emotional_intensity=0.4,
                summary="high yield gather",
                metadata={
                    "resource_type": "food",
                    "amount": 6,
                    "state_before": {
                        "hunger": 0.22,
                        "fatigue": 0.2,
                        "energy": 0.6,
                        "fear": 0.1,
                        "calm": 0.5,
                    },
                    "state_after": {
                        "hunger": 0.22,
                        "fatigue": 0.32,
                        "energy": 0.52,
                        "fear": 0.1,
                        "calm": 0.5,
                    },
                    "outcome_score": -0.2,
                },
            )
        )

        result = inducer.process_agent(agent, current_tick=2, lookback=6)
        self.assertTrue(
            any(
                rule.rule_text == "prefer gather at field for food"
                for rule in result.promoted_rules
            )
        )

    def test_gather_eat_loop_fast_tracks_food_route_rule(self) -> None:
        agent = make_agent()
        inducer = DirectExperienceRuleInducer(self.memory_store, support_threshold=3)
        self.memory_store.record_event(
            MemoryEvent(
                tick=1,
                location="field",
                agents_involved=[agent.agent_id],
                event_type="action_gather",
                emotional_intensity=0.4,
                summary="gathered food in the field",
                metadata={
                    "resource_type": "food",
                    "amount": 3,
                    "state_before": {
                        "hunger": 0.86,
                        "fatigue": 0.2,
                        "energy": 0.6,
                        "fear": 0.1,
                        "calm": 0.5,
                    },
                    "state_after": {
                        "hunger": 0.86,
                        "fatigue": 0.32,
                        "energy": 0.52,
                        "fear": 0.1,
                        "calm": 0.5,
                    },
                    "outcome_score": -0.2,
                },
            )
        )
        self.memory_store.record_event(
            MemoryEvent(
                tick=2,
                location="field",
                agents_involved=[agent.agent_id],
                event_type="action_eat",
                emotional_intensity=0.8,
                summary="ate gathered food in the field",
                metadata={
                    "inventory_used": True,
                    "state_before": {
                        "hunger": 0.88,
                        "fatigue": 0.32,
                        "energy": 0.52,
                        "fear": 0.1,
                        "calm": 0.5,
                    },
                    "state_after": {
                        "hunger": 0.28,
                        "fatigue": 0.32,
                        "energy": 0.62,
                        "fear": 0.08,
                        "calm": 0.56,
                    },
                    "outcome_score": 0.56,
                },
            )
        )

        result = inducer.process_agent(agent, current_tick=3, lookback=6)

        induced_rule = next(
            (
                rule
                for rule in result.promoted_rules
                if rule.rule_text == "prefer gather at field for food"
            ),
            None,
        )
        self.assertIsNotNone(induced_rule)
        self.assertEqual(induced_rule.status, "active")

        candidate = next(
            (
                entry
                for entry in self.memory_store.list_rule_candidates(agent.agent_id)
                if entry.candidate_key == "gather_success:field:food"
            ),
            None,
        )
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertGreaterEqual(candidate.support_count, 3)

    def test_choose_food_route_avoids_move_loop_when_already_in_field(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["field"].center
        agent.inventory["food"] = 0
        agent.hunger = 0.88
        planner = HTNPlanner(self.world)
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="field",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={},
            rules=[],
        )

        route = planner._choose_food_route(agent, context)

        self.assertIn(route["branch"], {"gather_here", "eat_now"})
        self.assertNotEqual(route["branch"], "gather_route")

    def test_route_trace_drops_stale_rule_bias_when_replanning(self) -> None:
        planner = HTNPlanner(self.world)
        goal = Goal(
            name="get_food",
            metadata={
                "planner_rule_modifier": 0.22,
                "planner_belief_modifier": 0.11,
                "planner_applied_rules": ["prefer gather at field for food"],
                "planner_applied_rule_ids": [7],
                "planner_context_reasons": ["field looked best earlier"],
                "target_agent_id": "agent_2",
            },
        )

        route_trace = planner._route_trace(
            goal,
            {"planner_context_reasons": ["tavern is the current fallback"]},
        )

        self.assertNotIn("planner_rule_modifier", route_trace)
        self.assertNotIn("planner_belief_modifier", route_trace)
        self.assertNotIn("planner_applied_rules", route_trace)
        self.assertEqual(
            route_trace["planner_context_reasons"],
            ["tavern is the current fallback"],
        )
        self.assertEqual(route_trace["target_agent_id"], "agent_2")

    def test_successful_gather_observes_resource_abundance(self) -> None:
        config = SimulationConfig(database_path=self.temp_dir / "abundance.db")
        engine = SimulationEngine(config, reset=True)
        try:
            agent = engine.agents[0]
            agent.position = engine.world.locations["field"].center
            engine.world.resource_levels["field"] = 0.96

            decision = ActionProposal(
                action_type="gather",
                reason="test abundance observation",
                predicted_outcome="should reveal that the field is productive",
            )
            engine.action_handler.execute(agent, decision)

            beliefs = engine.memory_store.list_beliefs(
                agent.agent_id,
                subject="field",
                predicate="has",
            )
            self.assertTrue(any(belief.object == "abundance" for belief in beliefs))
        finally:
            engine.close()

    def test_semantic_goal_name_collapses_primitive_substeps(self) -> None:
        root = Goal(name="survive")
        get_food = Goal(name="get_food")
        op_move = Goal(name="op_move")
        root.add_subgoal(get_food)
        get_food.add_subgoal(op_move)

        self.assertEqual(
            AgentCognitionPhase._semantic_goal_name([root, get_food, op_move]),
            "get_food",
        )
        self.assertEqual(
            AgentCognitionPhase._semantic_goal_name([], fallback="gather"),
            "get_food",
        )

    def test_curiosity_probe_skips_empty_investigation_without_signal(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["field"].center
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="field",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={},
            rules=[],
        )

        fake_engine = type(
            "FakeEngine",
            (),
            {"curiosity_engine": CuriosityEngine(random.Random(7))},
        )()
        hypothesis, actions = AgentCognitionPhase._build_curiosity_probe(
            fake_engine, agent, context
        )

        self.assertIsNone(hypothesis)
        self.assertEqual(actions, [])

    def test_local_safety_reinforcement_adds_safe_inference(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["well"].center
        agent.fear = 0.45
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="well",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={},
            rules=[],
        )
        fake_engine = type(
            "FakeEngine",
            (),
            {
                "world": self.world,
                "belief_engine": BeliefRevisionEngine(
                    self.memory_store, self.config, random.Random(5)
                ),
            },
        )()

        reinforced = AgentCognitionPhase._reinforce_local_safety(
            fake_engine, agent, context
        )
        beliefs = self.memory_store.list_beliefs(
            agent.agent_id, subject="well", predicate="is"
        )

        self.assertTrue(reinforced)
        self.assertTrue(any(belief.object == "safe" for belief in beliefs))

    def test_local_signal_override_prefers_investigate_when_noncritical(self) -> None:
        agent = make_agent()
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="forest",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[
                WorldStimulus(
                    event_type="noise_in_forest",
                    location_key="forest",
                    position=self.world.locations["forest"].center,
                    intensity=0.72,
                    summary="forest noise",
                    expires_at=12,
                )
            ],
            beliefs={},
            rules=[],
        )
        planned = ActionProposal(
            action_type="move",
            reason="part of plan",
            predicted_outcome="planning outcome",
            target_location="well",
        )
        reactive = ActionProposal(
            action_type="investigate",
            reason="react to signal",
            predicted_outcome="confirm danger",
            target_location="forest",
            base_score=0.7,
        )

        should_override = AgentCognitionPhase._should_override_for_local_signal(
            agent, context, planned, reactive
        )

        self.assertTrue(should_override)

    def test_low_energy_agents_plan_rest_even_without_high_fatigue(self) -> None:
        agent = make_agent()
        agent.energy = 0.08
        agent.hunger = 0.2
        agent.fatigue = 0.25
        agent.curiosity = 0.1
        planner = HTNPlanner(self.world)

        decision = planner.get_next_action(agent, [agent])

        self.assertIsNotNone(decision)
        self.assertEqual(decision["action_type"], "move")
        self.assertEqual(decision["metadata"]["target"], agent.home_key)

    def test_planner_prefers_safe_tavern_rest_when_home_is_dangerous(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["well"].center
        agent.energy = 0.10
        agent.hunger = 0.2
        agent.fatigue = 0.5  # tired, but able to walk to a shelter
        planner = HTNPlanner(self.world)

        home_danger = BeliefRecord(
            belief_id=None,
            agent_id=agent.agent_id,
            subject=agent.home_key,
            predicate="is",
            object="dangerous",
            confidence=0.88,
            source_type="observation",
            source_agent_id=None,
            created_at=1,
            updated_at=1,
            evidence_count=3,
        )
        tavern_safe = BeliefRecord(
            belief_id=None,
            agent_id=agent.agent_id,
            subject="tavern",
            predicate="is",
            object="safe",
            confidence=0.92,
            source_type="observation",
            source_agent_id=None,
            created_at=1,
            updated_at=1,
            evidence_count=3,
        )
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="well",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={
                (agent.home_key, "is", "dangerous"): home_danger,
                ("tavern", "is", "safe"): tavern_safe,
            },
            rules=[],
        )

        decision = planner.get_next_action(agent, [agent], context)

        self.assertIsNotNone(decision)
        self.assertEqual(decision["action_type"], "move")
        self.assertEqual(decision["metadata"]["target"], "tavern")
        self.assertGreater(decision["metadata"].get("planner_belief_modifier", 0.0), 0.0)

    def test_rule_backed_food_route_interrupts_stale_explore_goal(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["well"].center
        agent.inventory["food"] = 0
        agent.hunger = 0.24
        agent.fatigue = 0.18
        planner = HTNPlanner(self.world)

        root = Goal(name="survive")
        explore = Goal(name="explore", priority=1.0)
        op_move = Goal(name="op_move", metadata={"target": "forest"})
        root.add_subgoal(explore)
        explore.add_subgoal(op_move)
        agent.goal_stack = [root, explore, op_move]

        gather_rule = self.memory_store.upsert_rule(
            agent_id=agent.agent_id,
            rule_text="prefer gather at field for food",
            condition_json={"location": "field"},
            effect_json={"prefer_action": "gather", "prefer_location": "field"},
            confidence=0.84,
            last_validated_at=8,
            status="active",
            priority=4,
            specificity_score=0.36,
            origin_type="direct_experience",
        )
        abundance_belief = BeliefRecord(
            belief_id=None,
            agent_id=agent.agent_id,
            subject="field",
            predicate="has",
            object="abundance",
            confidence=0.72,
            source_type="observation",
            source_agent_id=None,
            created_at=8,
            updated_at=8,
            evidence_count=2,
        )
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="well",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={("field", "has", "abundance"): abundance_belief},
            rules=[gather_rule],
        )

        decision = planner.get_next_action(agent, [agent], context)

        self.assertIsNotNone(decision)
        self.assertEqual(decision["action_type"], "move")
        self.assertEqual(decision["metadata"]["target"], "field")
        self.assertIn(
            "prefer gather at field for food",
            decision["metadata"].get("planner_applied_rules", []),
        )

    def test_food_route_trace_propagates_to_gather_and_eat_substeps(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["well"].center
        agent.inventory["food"] = 0
        agent.hunger = 0.88
        planner = HTNPlanner(self.world)
        goal = Goal(name="get_food")

        gather_rule = self.memory_store.upsert_rule(
            agent_id=agent.agent_id,
            rule_text="prefer gather at field for food",
            condition_json={"location": "field"},
            effect_json={"prefer_action": "gather", "prefer_location": "field"},
            confidence=0.9,
            last_validated_at=10,
            status="active",
            priority=4,
            specificity_score=0.36,
            origin_type="direct_experience",
        )
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="well",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={},
            rules=[gather_rule],
        )

        result = planner._decompose_goal(agent, goal, context)

        self.assertIsNone(result)
        self.assertEqual([step.name for step in goal.subgoals], ["op_move", "op_gather", "op_eat"])
        self.assertIn(
            "prefer gather at field for food",
            goal.subgoals[1].metadata.get("planner_applied_rules", []),
        )
        self.assertIn(
            "prefer gather at field for food",
            goal.subgoals[2].metadata.get("planner_applied_rules", []),
        )

    def test_low_food_buffer_prefers_replenish_route_over_inventory_eat(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["well"].center
        agent.inventory["food"] = 2
        agent.hunger = 0.24
        planner = HTNPlanner(self.world)
        goal = Goal(name="get_food")

        gather_rule = self.memory_store.upsert_rule(
            agent_id=agent.agent_id,
            rule_text="prefer gather at field for food",
            condition_json={"location": "field"},
            effect_json={"prefer_action": "gather", "prefer_location": "field"},
            confidence=0.88,
            last_validated_at=10,
            status="active",
            priority=4,
            specificity_score=0.36,
            origin_type="direct_experience",
        )
        abundance_belief = BeliefRecord(
            belief_id=None,
            agent_id=agent.agent_id,
            subject="field",
            predicate="has",
            object="abundance",
            confidence=0.74,
            source_type="observation",
            source_agent_id=None,
            created_at=10,
            updated_at=10,
            evidence_count=2,
        )
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="well",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={("field", "has", "abundance"): abundance_belief},
            rules=[gather_rule],
        )

        result = planner._decompose_goal(agent, goal, context)

        self.assertIsNone(result)
        self.assertEqual([step.name for step in goal.subgoals], ["op_move", "op_gather", "op_eat"])

    def test_explore_goal_decomposes_into_local_investigation(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["forest"].center
        planner = HTNPlanner(self.world)
        goal = Goal(name="explore")
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="forest",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[
                WorldStimulus(
                    event_type="noise_in_forest",
                    location_key="forest",
                    position=self.world.locations["forest"].center,
                    intensity=0.78,
                    summary="forest signal",
                    expires_at=18,
                )
            ],
            beliefs={},
            rules=[],
        )

        result = planner._decompose_goal(agent, goal, context)

        self.assertIsNone(result)
        self.assertEqual(len(goal.subgoals), 1)
        self.assertEqual(goal.subgoals[0].name, "op_investigate")
        self.assertIn(
            "planner_context_reasons",
            goal.subgoals[0].metadata,
        )

    def test_salient_signal_suppresses_experiment_goal(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["forest"].center
        agent.curiosity = 0.9
        planner = HTNPlanner(
            self.world,
            experiment_engine=type(
                "ExpEngine", (), {"get_available_items": lambda self, _: ["wood", "stone"]}
            )(),
        )
        self.world.add_stimulus(
            WorldStimulus(
                event_type="noise_in_forest",
                location_key="forest",
                position=agent.position,
                intensity=0.8,
                summary="danger",
                expires_at=8,
            )
        )

        planner._generate_high_level_goals(agent, [agent])

        self.assertFalse(any(goal.name == "experiment" for goal in agent.goal_stack[0].subgoals))

    def test_stable_resource_pattern_setup_forces_food_learning_pressure(self) -> None:
        agent = make_agent()
        apply_scenario_setup("G", self.world, [agent], random.Random(3))

        self.assertLessEqual(agent.inventory["food"], 1)
        self.assertGreaterEqual(agent.hunger, 0.78)
        self.assertLessEqual(self.world.resource_levels["tavern"], 0.38)

    def test_investigate_option_penalizes_safe_locations_after_false_alarm(self) -> None:
        agent = make_agent()
        agent.position = self.world.locations["forest"].center
        utility = UtilityDecisionEngine()
        stimulus = WorldStimulus(
            event_type="noise_in_forest",
            location_key="forest",
            position=agent.position,
            intensity=0.7,
            summary="forest noise",
            expires_at=20,
        )
        safe_belief = BeliefRecord(
            belief_id=None,
            agent_id=agent.agent_id,
            subject="forest",
            predicate="is",
            object="safe",
            confidence=0.8,
            source_type="observation",
            source_agent_id=None,
            created_at=1,
            updated_at=1,
            evidence_count=2,
        )
        penalized_context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="forest",
            nearby_agents=[],
            recent_events=[
                MemoryEvent(
                    tick=3,
                    location="forest",
                    agents_involved=[agent.agent_id],
                    event_type="action_investigate",
                    emotional_intensity=0.3,
                    summary="false alarm",
                    metadata={
                        "stimulus_type": None,
                        "observation_beliefs": ["forest is safe"],
                    },
                )
            ],
            nearby_stimuli=[stimulus],
            beliefs={("forest", "is", "safe"): safe_belief},
            rules=[],
        )
        baseline_context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="forest",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[stimulus],
            beliefs={},
            rules=[],
        )

        penalized_option = utility._investigate_option(agent, penalized_context)
        baseline_option = utility._investigate_option(agent, baseline_context)

        self.assertIsNotNone(penalized_option)
        self.assertIsNotNone(baseline_option)
        self.assertLess(penalized_option.score, baseline_option.score)

    def test_rule_specialization_after_failures(self) -> None:
        agent = make_agent()
        self.memory_store.upsert_rule(
            agent_id=agent.agent_id,
            rule_text="avoid forest when fear is elevated",
            condition_json={"location": "forest", "fear_min": 0.4},
            effect_json={"avoid_location": "forest", "predicted_risk_bias": -0.2},
            confidence=0.7,
            last_validated_at=6,
            failure_increment=2,
            append_failure_context={"location": "forest", "is_night": True},
            status="active",
            priority=2,
            specificity_score=0.5,
        )
        self.memory_store.upsert_rule(
            agent_id=agent.agent_id,
            rule_text="avoid forest when fear is elevated",
            condition_json={"location": "forest", "fear_min": 0.4},
            effect_json={"avoid_location": "forest", "predicted_risk_bias": -0.2},
            confidence=0.68,
            last_validated_at=7,
            failure_increment=1,
            append_failure_context={"location": "forest", "is_night": True},
            status="active",
            priority=2,
            specificity_score=0.5,
        )
        context = ReflectionContext(
            agent_id=agent.agent_id,
            agent_state=agent,
            current_tick=8,
            day_length=24,
            recent_events=[],
            beliefs=[],
            rules=self.memory_store.list_rules(agent.agent_id, limit=10),
            memory_store=self.memory_store,
        )

        findings = RuleFailurePattern().match(context)
        self.assertEqual(len(findings), 1)
        rule_payload = findings[0].rule_payload
        self.assertIsNotNone(rule_payload)
        self.assertEqual(rule_payload["condition_json"]["is_night"], True)
        self.assertIsNotNone(rule_payload["parent_rule_id"])

    def test_temporal_pattern_detection(self) -> None:
        agent = make_agent()
        context = ReflectionContext(
            agent_id=agent.agent_id,
            agent_state=agent,
            current_tick=20,
            day_length=24,
            recent_events=[
                MemoryEvent(18, "forest", [agent.agent_id], "noise_in_forest", 0.8, "night signal"),
                MemoryEvent(19, "forest", [agent.agent_id], "agent_conflict", 0.7, "night signal"),
                MemoryEvent(10, "forest", [agent.agent_id], "noise_in_forest", 0.4, "day signal"),
            ],
            beliefs=[],
            rules=[],
            memory_store=self.memory_store,
        )
        findings = NightDangerPattern().match(context)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule_payload["condition_json"]["is_night"], True)

    def test_resource_loop_pattern_promotes_abundant_food_route(self) -> None:
        agent = make_agent()
        abundance_belief = BeliefRecord(
            belief_id=None,
            agent_id=agent.agent_id,
            subject="field",
            predicate="has",
            object="abundance",
            confidence=0.64,
            source_type="observation",
            source_agent_id=None,
            created_at=10,
            updated_at=10,
            evidence_count=1,
        )
        context = ReflectionContext(
            agent_id=agent.agent_id,
            agent_state=agent,
            current_tick=12,
            day_length=24,
            recent_events=[
                MemoryEvent(
                    10,
                    "field",
                    [agent.agent_id],
                    "action_gather",
                    0.4,
                    "gathered food",
                    metadata={"resource_type": "food", "amount": 3},
                ),
                MemoryEvent(
                    11,
                    "field",
                    [agent.agent_id],
                    "action_eat",
                    0.8,
                    "ate gathered food",
                    metadata={"outcome_score": 0.56},
                ),
            ],
            beliefs=[abundance_belief],
            rules=[],
            memory_store=self.memory_store,
        )

        findings = ResourceLoopPattern().match(context)

        self.assertEqual(len(findings), 1)
        self.assertEqual(
            findings[0].belief_payload["object_value"],
            "abundance",
        )
        self.assertEqual(
            findings[0].rule_payload["rule_text"],
            "prefer gather at field for food",
        )
        self.assertEqual(findings[0].rule_payload["status"], "active")

    def test_rule_conflict_resolution(self) -> None:
        agent = make_agent()
        general_rule = self.memory_store.upsert_rule(
            agent_id=agent.agent_id,
            rule_text="avoid forest",
            condition_json={"location": "forest"},
            effect_json={"avoid_location": "forest"},
            confidence=0.8,
            last_validated_at=1,
            status="active",
            priority=1,
            specificity_score=0.4,
        )
        specific_rule = self.memory_store.upsert_rule(
            agent_id=agent.agent_id,
            rule_text="investigate forest when danger repeats",
            condition_json={"location": "forest", "is_night": False},
            effect_json={"prefer_location": "forest"},
            confidence=0.85,
            last_validated_at=2,
            status="active",
            priority=4,
            specificity_score=0.9,
        )
        self.world.tick = 12
        proposal = ActionProposal(action_type="move", reason="test", predicted_outcome="test", target_location="forest")
        context = DecisionContext(
            config=self.config,
            world=self.world,
            current_location="well",
            nearby_agents=[],
            recent_events=[],
            nearby_stimuli=[],
            beliefs={},
            rules=[general_rule, specific_rule],
        )
        evaluation = ActionRuleEngine().evaluate(agent, context, proposal)
        self.assertTrue(any("location:forest" in conflict for conflict in evaluation.conflicts))
        self.assertGreater(evaluation.total_modifier, 0.0)

    def test_false_alarm_creates_safe_signal(self) -> None:
        agent = make_agent()
        context = ReflectionContext(
            agent_id=agent.agent_id,
            agent_state=agent,
            current_tick=12,
            day_length=24,
            recent_events=[
                MemoryEvent(
                    10,
                    "forest",
                    [agent.agent_id],
                    "action_investigate",
                    0.4,
                    "false alarm",
                    metadata={"stimulus_type": None, "observation_beliefs": ["forest is safe"]},
                ),
                MemoryEvent(
                    11,
                    "forest",
                    [agent.agent_id],
                    "action_investigate",
                    0.3,
                    "false alarm",
                    metadata={"stimulus_type": None, "observation_beliefs": ["forest is safe"]},
                ),
            ],
            beliefs=[],
            rules=[],
            memory_store=self.memory_store,
        )
        findings = FalseAlarmPattern().match(context)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].belief_payload["object_value"], "safe")

    def test_active_rule_can_veto_planned_action(self) -> None:
        self.memory_store.close()  # a village can only be open once
        engine = SimulationEngine(replace(self.config, persist_interval=0), reset=True)
        try:
            agent = engine.agents[0]
            for other in engine.agents[1:]:
                other.is_alive = False

            agent.position = engine.world.locations["forest"].center
            agent.fear = 0.9
            agent.fatigue = 0.8
            agent.energy = 0.35
            agent.hunger = 0.2
            engine.world.tick = 20

            engine.memory_store.upsert_rule(
                agent_id=agent.agent_id,
                rule_text="avoid investigate at forest at night",
                condition_json={"location": "forest", "is_night": True},
                effect_json={
                    "avoid_action": "investigate",
                    "information_gain_bias": -0.12,
                    "predicted_risk_bias": -0.08,
                },
                confidence=0.9,
                last_validated_at=20,
                status="active",
                priority=4,
                specificity_score=0.7,
            )
            engine.planner.get_next_action = lambda *_args, **_kwargs: {
                "action_type": "investigate",
                "metadata": {"reason": "forced investigate"},
            }

            engine.step()

            self.assertNotEqual(agent.last_action, "investigate")
            self.assertEqual(
                engine.memory_store.list_events({"action_investigate"}),
                [],
            )
        finally:
            engine.close()

    def test_planner_trace_metadata_is_recorded_on_planned_action(self) -> None:
        self.memory_store.close()  # a village can only be open once
        engine = SimulationEngine(replace(self.config, persist_interval=0), reset=True)
        try:
            agent = engine.agents[0]
            for other in engine.agents[1:]:
                other.is_alive = False

            agent.position = engine.world.locations["well"].center
            engine.planner.get_next_action = lambda *_args, **_kwargs: {
                "action_type": "move",
                "metadata": {
                    "target": "tavern",
                    "reason": "planner trace test",
                    "planner_rule_modifier": 0.11,
                    "planner_belief_modifier": 0.09,
                    "planner_applied_rules": ["planner-favored tavern route"],
                    "planner_applied_rule_ids": [99],
                },
            }

            engine.step()

            action_event = next(
                event
                for event in engine.memory_store.list_events({"action_move"})
                if event.agents_involved == [agent.agent_id]
            )
            trace = action_event.metadata["decision_trace"]

            self.assertGreaterEqual(trace["rule_modifier"], 0.11)
            self.assertGreaterEqual(trace["belief_modifier"], 0.09)
            self.assertIn("planner-favored tavern route", trace["applied_rules"])
            self.assertIn(99, trace["applied_rule_ids"])
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
