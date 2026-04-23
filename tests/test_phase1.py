from __future__ import annotations

import sqlite3
import tempfile

import pytest

from village_sim.cognition.forward_model import (
    ForwardModelManager,
    NeuralForwardModel,
    PREDICTED_DELTAS,
)
from village_sim.memory.hierarchical_memory import (
    HierarchicalMemory,
    SemanticConsolidator,
    SemanticFact,
)
from village_sim.memory.models import MemoryEvent
from village_sim.simulation.baselines import (
    GreedyController,
    OracleController,
    RandomController,
)


# ---------------------------------------------------------------------------
# Neural Forward Model
# ---------------------------------------------------------------------------


class TestNeuralForwardModel:
    def test_predict_shape_and_keys(self):
        fm = NeuralForwardModel("agent_1", seed=42)
        state = {
            "hunger": 0.5,
            "fatigue": 0.3,
            "energy": 0.7,
            "health": 1.0,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.4,
            "age": 100,
            "is_night": False,
        }
        pred = fm.predict(state, "eat", "field")
        assert set(pred.keys()) == set(PREDICTED_DELTAS)
        for v in pred.values():
            assert isinstance(v, float)

    def test_record_and_train(self):
        fm = NeuralForwardModel("agent_2", seed=42)
        before = {
            "hunger": 0.5,
            "fatigue": 0.3,
            "energy": 0.7,
            "health": 1.0,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.4,
            "age": 100,
            "is_night": False,
        }
        after = dict(before)
        after["hunger"] = 0.45  # delta = -0.05
        after["energy"] = 0.72  # delta = +0.02

        # Need enough samples to trigger a training step
        for _ in range(15):
            fm.record_experience(before, after, "eat", "field")

        loss = fm.train_step()
        assert loss is not None
        assert loss >= 0.0
        assert fm.is_warm
        assert fm.running_loss is not None

    def test_manager_lifecycle(self):
        mgr = ForwardModelManager()
        m1 = mgr.get_or_create("a1", seed=1)
        m2 = mgr.get_or_create("a2", seed=2)
        assert mgr.get("a1") is m1
        assert mgr.get("a2") is m2
        mgr.remove("a1")
        assert mgr.get("a1") is None

        losses = mgr.train_all()
        # Both have empty replay buffers -> None losses
        assert losses == {"a2": None}

    def test_state_dict_roundtrip(self):
        fm = NeuralForwardModel("agent_3", seed=7)
        before = {
            "hunger": 0.5,
            "fatigue": 0.3,
            "energy": 0.7,
            "health": 1.0,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.4,
            "age": 50,
            "is_night": True,
        }
        after = dict(before)
        after["hunger"] = 0.4
        for _ in range(12):
            fm.record_experience(before, after, "gather", "forest")
        fm.train_step()

        state = fm.state_dict()
        fm2 = NeuralForwardModel("agent_3", seed=7)
        fm2.load_state_dict(state)
        assert fm2._step_count == state["step_count"]
        # Replay buffer is not persisted; we just verify weights loaded
        pred1 = fm.predict(before, "gather", "forest")
        pred2 = fm2.predict(before, "gather", "forest")
        assert pred1 == pytest.approx(pred2, abs=1e-6)


# ---------------------------------------------------------------------------
# Hierarchical Memory
# ---------------------------------------------------------------------------


class TestSemanticConsolidator:
    def test_consolidate_forest_danger(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        sc = SemanticConsolidator(conn)

        events = [
            MemoryEvent(
                tick=i,
                location="forest",
                agents_involved=["a1"],
                event_type="noise_in_forest",
                emotional_intensity=0.8,
                summary="noise",
            )
            for i in range(5)
        ]
        facts = sc.consolidate("a1", events, current_tick=10)
        assert len(facts) >= 1
        fact = facts[0]
        assert fact.subject == "forest"
        assert fact.predicate == "is"
        assert fact.object == "dangerous"
        assert fact.confidence > 0.3

        # Reloading should update confidence, not create duplicates
        facts2 = sc.consolidate("a1", events, current_tick=11)
        assert len(facts2) == len(facts)

    def test_load_facts(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        sc = SemanticConsolidator(conn)

        events = [
            MemoryEvent(
                tick=i,
                location="field",
                agents_involved=["a2"],
                event_type="gather_success",
                emotional_intensity=0.5,
                summary="gathered food",
            )
            for i in range(4)
        ]
        sc.consolidate("a2", events, current_tick=5)
        loaded = sc.load_facts("a2")
        assert len(loaded) >= 1

    def test_hierarchical_memory_query(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        # Prime the connection with minimal schema that knowledge repo expects
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rules (
                rule_id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT NOT NULL,
                rule_text TEXT NOT NULL,
                condition_json TEXT NOT NULL,
                effect_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                usage_count INTEGER NOT NULL DEFAULT 0,
                last_validated_at INTEGER NOT NULL,
                tested_count INTEGER NOT NULL DEFAULT 0,
                success_count INTEGER NOT NULL DEFAULT 0,
                failure_count INTEGER NOT NULL DEFAULT 0,
                last_used_at INTEGER,
                status TEXT NOT NULL DEFAULT 'candidate',
                supporting_evidence_count INTEGER NOT NULL DEFAULT 0,
                contradicting_evidence_count INTEGER NOT NULL DEFAULT 0,
                failure_contexts_json TEXT NOT NULL DEFAULT '[]',
                priority INTEGER NOT NULL DEFAULT 0,
                specificity_score REAL NOT NULL DEFAULT 0.0,
                origin_type TEXT NOT NULL DEFAULT 'reflection',
                parent_rule_id INTEGER,
                last_success_at INTEGER,
                last_failure_at INTEGER,
                UNIQUE(agent_id, rule_text)
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tick INTEGER NOT NULL,
                location TEXT NOT NULL,
                agents_involved TEXT NOT NULL,
                event_type TEXT NOT NULL,
                emotional_intensity REAL NOT NULL,
                summary TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            """
        )
        hm = HierarchicalMemory(conn)

        # No data yet, should return empty-ish structures
        snapshot = hm.query("a1")
        assert "episodic" in snapshot
        assert "semantic" in snapshot
        assert "procedural" in snapshot


# ---------------------------------------------------------------------------
# Baseline Controllers
# ---------------------------------------------------------------------------


class MockEngine:
    def __init__(
        self, hunger=0.0, fatigue=0.0, energy=1.0, fear=0.0, health=1.0, food=0
    ):
        self.world = MockWorld()
        self.agents = []


class MockWorld:
    def __init__(self):
        self.is_night = False
        self._resources = {"field": 0.5, "forest": 0.3}

    def location_key_at(self, position):
        return "field"

    def available_resource(self, key):
        return self._resources.get(key, 0.0)


class MockAgent:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        self.inventory = kwargs.get("inventory", {"food": 0})
        self.position = kwargs.get("position", None)
        self.home_key = kwargs.get("home_key", "house_1")


class TestBaselineControllers:
    def test_random_controller_returns_proposal(self):
        ctrl = RandomController()
        agent = MockAgent(hunger=0.5, fatigue=0.5, energy=0.5, fear=0.1)
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        assert prop.action_type in RandomController.ACTIONS
        assert prop.target_location in RandomController.LOCATIONS

    def test_greedy_critical_hunger(self):
        ctrl = GreedyController()
        agent = MockAgent(hunger=0.8, fatigue=0.2, energy=0.6, fear=0.1, food=1)
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        # Should try to eat or move to food
        assert prop.action_type in ("eat", "move")

    def test_greedy_critical_fatigue(self):
        ctrl = GreedyController()
        agent = MockAgent(hunger=0.2, fatigue=0.8, energy=0.2, fear=0.1)
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        assert prop.action_type in ("rest", "move")

    def test_oracle_prefers_gather_when_healthy(self):
        ctrl = OracleController()
        agent = MockAgent(
            hunger=0.2,
            fatigue=0.2,
            energy=0.9,
            fear=0.0,
            health=1.0,
            inventory={"food": 5},
        )
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        # Oracle should gather or move optimally when all needs are low
        assert prop.action_type in ("gather", "move")

    def test_oracle_eats_when_hungry(self):
        ctrl = OracleController()
        agent = MockAgent(
            hunger=0.6,
            fatigue=0.2,
            energy=0.9,
            fear=0.0,
            inventory={"food": 3},
        )
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        assert prop.action_type == "eat"
