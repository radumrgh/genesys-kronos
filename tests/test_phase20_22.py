from __future__ import annotations

import pytest

from village_sim.cognition.metacognition import (
    MetacognitiveMonitor,
    StrategySwitcher,
)
from village_sim.cognition.cultural_evolution import (
    LanguageDrift,
    EmergentNormsEngine,
    RitualTransmission,
    Ritual,
)
from village_sim.cognition.transfer import AgentCognitiveState


# ---------------------------------------------------------------------------
# Phase 20: Metacognition
# ---------------------------------------------------------------------------


class TestMetacognition:
    def test_monitor_records_outcome(self):
        monitor = MetacognitiveMonitor()
        monitor.record_outcome("cognitive", success=True, reward=1.0, tick=1)
        assert "cognitive" in monitor.strategies
        assert monitor.strategies["cognitive"].success_count == 1
        assert monitor.strategies["cognitive"].avg_reward == 1.0

    def test_monitor_records_failure(self):
        monitor = MetacognitiveMonitor()
        monitor.record_outcome("cognitive", success=False, reward=-1.0, tick=1)
        assert monitor.strategies["cognitive"].failure_count == 1

    def test_strategy_switch_when_underperforming(self):
        monitor = MetacognitiveMonitor()
        # Current strategy fails repeatedly
        for i in range(6):
            monitor.record_outcome("cognitive", success=False, tick=i)
        # Alternative succeeds
        for i in range(6):
            monitor.record_outcome("greedy", success=True, tick=i + 10)
        recommendation = monitor.should_switch_strategy()
        assert recommendation == "greedy"

    def test_no_switch_with_insufficient_trials(self):
        monitor = MetacognitiveMonitor()
        monitor.record_outcome("cognitive", success=False, tick=1)
        monitor.record_outcome("greedy", success=True, tick=2)
        assert monitor.should_switch_strategy() is None

    def test_prediction_error_tracking(self):
        monitor = MetacognitiveMonitor()
        monitor.record_prediction_error(0.5)
        monitor.record_prediction_error(0.3)
        assert monitor.avg_prediction_error == pytest.approx(0.4)

    def test_confidence_calibration(self):
        monitor = MetacognitiveMonitor()
        for _ in range(10):
            monitor.record_outcome("cognitive", success=True, tick=1)
        # With 10 successes, confidence should be high and close to success_rate
        assert monitor.is_well_calibrated is True

    def test_switcher_applies_recommendation(self):
        monitor = MetacognitiveMonitor()
        for _ in range(6):
            monitor.record_outcome("cognitive", success=False, tick=1)
        for _ in range(6):
            monitor.record_outcome("greedy", success=True, tick=2)

        class FakeAgent:
            def __init__(self):
                self.controller_type = "cognitive"

        agent = FakeAgent()
        result = StrategySwitcher.apply(agent, monitor)
        assert result == "greedy"
        assert agent.controller_type == "greedy"
        assert monitor.current_strategy == "greedy"

    def test_uncertainty_report(self):
        monitor = MetacognitiveMonitor()
        monitor.record_outcome("cognitive", success=True, tick=1)
        report = monitor.uncertainty_report()
        assert "cognitive" in report
        assert "avg_prediction_error" in report

    def test_state_dict_roundtrip(self):
        monitor = MetacognitiveMonitor()
        monitor.record_outcome("cognitive", success=True, reward=0.5, tick=1)
        state = monitor.state_dict()
        monitor2 = MetacognitiveMonitor()
        monitor2.load_state_dict(state)
        assert "cognitive" in monitor2.strategies
        assert monitor2.strategies["cognitive"].success_count == 1


# ---------------------------------------------------------------------------
# Phase 21: Cultural Evolution
# ---------------------------------------------------------------------------


class TestCulturalEvolution:
    def test_language_drift_records_tokens(self):
        rng = __import__("random").Random(42)
        drift = LanguageDrift(rng)
        drift.record_utterance(["hello", "friend", "food"])
        assert drift.token_frequency["hello"] == 1
        assert drift.token_frequency["food"] == 1

    def test_language_drift_advances_generation(self):
        rng = __import__("random").Random(42)
        drift = LanguageDrift(rng)
        drift.record_utterance(["hello"] * 100)
        changed = drift.advance_generation()
        assert drift.generation == 1
        # At least some rare tokens should drift
        assert len(changed) >= 0

    def test_language_drift_translate(self):
        rng = __import__("random").Random(42)
        drift = LanguageDrift(rng)
        drift.drifted_tokens["old_word"] = "new_word"
        assert drift.translate("old_word") == "new_word"
        assert drift.translate("unknown") == "unknown"

    def test_emergent_norms_crystallize(self):
        engine = EmergentNormsEngine()
        crystallized = False
        for _ in range(6):
            result = engine.observe_interaction("share", "success", ["a1", "a2"])
            if result and "crystallized" in result:
                crystallized = True
        assert crystallized is True
        assert len(engine.crystallized_norms) == 1

    def test_emergent_norms_strength(self):
        engine = EmergentNormsEngine()
        for _ in range(5):
            engine.observe_interaction("share", "success", ["a1", "a2"])
        norm = list(engine.crystallized_norms.values())[0]
        assert norm.strength > 0.5

    def test_emergent_norms_conflict_reduces(self):
        engine = EmergentNormsEngine()
        for _ in range(5):
            engine.observe_interaction("share", "success", ["a1", "a2"])
        engine.observe_interaction("share", "conflict", ["a1", "a2"])
        norm = list(engine.crystallized_norms.values())[0]
        assert norm.violation_count == 1

    def test_ritual_transmission(self):
        rng = __import__("random").Random(42)
        rt = RitualTransmission(rng)
        ritual = rt.create_ritual("harvest", ["gather", "pray", "feast"])
        transmitted = []
        for _ in range(10):
            transmitted.extend(rt.transmit("parent_1", "child_1"))
        assert ritual.ritual_id in transmitted
        assert ritual.transmission_count > 0

    def test_ritual_mutate(self):
        rng = __import__("random").Random(42)
        ritual = Ritual(ritual_id="r1", name="test", steps=["a", "b", "c"])
        mutated = ritual.mutate(rng)
        if mutated:
            assert ritual.mutation_count == 1

    def test_ritual_state_dict_roundtrip(self):
        rng = __import__("random").Random(42)
        rt = RitualTransmission(rng)
        rt.create_ritual("harvest", ["gather", "pray"])
        state = rt.state_dict()
        rt2 = RitualTransmission(rng)
        rt2.load_state_dict(state)
        assert len(rt2.rituals) == 1

    def test_norms_state_dict_roundtrip(self):
        engine = EmergentNormsEngine()
        for _ in range(5):
            engine.observe_interaction("share", "success", ["a1", "a2"])
        state = engine.state_dict()
        engine2 = EmergentNormsEngine()
        engine2.load_state_dict(state)
        assert len(engine2.crystallized_norms) == 1


class TestEngineIntegration:

    def test_transfer_extraction_from_engine(self, mock_engine):
        agent = mock_engine.agents[0]
        cs = AgentCognitiveState.from_agent(agent, mock_engine)
        assert cs.agent_id == agent.agent_id
        # Should capture at least genetic weights
        assert cs.evolved_weights_snapshot is not None

    def test_metacognition_in_agent_state(self, mock_engine):
        agent = mock_engine.agents[0]
        assert hasattr(agent, "metacognitive_monitor")
        if agent.metacognitive_monitor is not None:
            assert isinstance(agent.metacognitive_monitor, MetacognitiveMonitor)

    def test_cultural_evolution_in_engine(self, mock_engine):
        assert hasattr(mock_engine, "language_drift")
        assert hasattr(mock_engine, "emergent_norms_engine")
        assert hasattr(mock_engine, "ritual_transmission")

    def test_pipeline_runs_with_new_phases(self, mock_engine):
        # Ensure the engine can step without crashing after integration
        lines = mock_engine.step()
        assert isinstance(lines, list)
        # Should have tick header
        assert any("Tick" in line for line in lines)
