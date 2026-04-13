from __future__ import annotations

import shutil
import unittest
import uuid
from pathlib import Path

from village_sim.agents.models import AgentState
from village_sim.cognition.patterns.base import ReflectionContext
from village_sim.cognition.patterns.danger_patterns import FalseAlarmPattern, NightDangerPattern
from village_sim.cognition.patterns.meta_patterns import RuleFailurePattern
from village_sim.cognition.rule_engine import ActionRuleEngine
from village_sim.cognition.rule_induction import DirectExperienceRuleInducer
from village_sim.cognition.utility import ActionProposal, DecisionContext
from village_sim.config import SimulationConfig
from village_sim.memory.models import MemoryEvent
from village_sim.memory.store import MemoryStore
from village_sim.world import build_default_world
from village_sim.world.models import GridPosition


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


if __name__ == "__main__":
    unittest.main()
