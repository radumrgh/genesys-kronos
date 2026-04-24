from __future__ import annotations

import pytest
from village_sim.cognition.narrative_identity import NarrativeSelf
from village_sim.cognition.myth import MythEngine
from village_sim.cognition.cultural_evolution import EmergentNormsEngine
from village_sim.cognition.metacognition import MetacognitiveMonitor, CognitiveStrategy
from village_sim.simulation.engine import SimulationEngine
from village_sim.config import SimulationConfig

class TestEgoAndNarrative:
    def test_ego_strength_resonance(self):
        ns = NarrativeSelf()
        # High resonance success
        ns.add_event(1, "success", "huge win", 0.9)
        assert ns.identity_traits["ego_strength"] > 0.5
        
        # Ego magnification: a small failure should be dampened
        initial_ego = ns.identity_traits["ego_strength"]
        # High ego makes failures resonate less negatively
        ns.add_event(2, "failure", "minor loss", -0.2)
        # With high ego, the impact of failure is reduced, but ego might still slightly drop or grow depending on target_ego logic
        # target_ego = 0.5 + (pos_res * 0.05) - (neg_res * 0.03)
        assert ns.identity_traits["ego_strength"] > 0.5

    def test_existential_crisis_trigger(self):
        ns = NarrativeSelf()
        # Repeated failures
        for i in range(30): # More trials to drop ego significantly
            ns.add_event(i, "failure", "bad luck", -0.8)
        
        traits = ns.identity_traits
        assert traits["ego_strength"] < 0.2
        assert traits["is_in_crisis"] > 0.5

class TestMythsAndRituals:
    def test_myth_crystallization(self):
        engine = MythEngine()
        engine.create_myth_from_event("The Great Harvest", 0.8, 1)
        # Prevalence needs to be high to be "resonant"
        mid = list(engine.myths.keys())[0]
        engine.update_myth_prevalence(mid, 0.5)
        
        myths = engine.get_resonant_myths()
        assert any("Harvest" in m.name for m in myths)

class TestCognitiveDissonance:
    def test_metacognitive_ego_bias(self):
        monitor = MetacognitiveMonitor()
        # Set up some failure history
        monitor.strategies["cognitive"] = CognitiveStrategy(
            name="cognitive",
            success_count=1,
            failure_count=10
        )
        
        # High ego should make monitor more stubborn (denial bias)
        # dynamic_threshold = 0.3 * (1.5 - 0.9) = 0.3 * 0.6 = 0.18
        # success_rate = 1/11 = 0.09. 0.09 < 0.18. 
        # Wait, if rate < threshold, it SHOULD switch.
        # But high ego makes threshold LOWER (1.5 - 0.9 = 0.6), so they admit failure LESS easily.
        
        # If ego = 0.9, threshold = 0.3 * 0.6 = 0.18
        # If ego = 0.1, threshold = 0.3 * 1.4 = 0.42
        
        monitor.strategies["cognitive"].success_count = 2
        monitor.strategies["cognitive"].failure_count = 8
        # Rate = 0.2
        
        # High ego (0.9): threshold 0.18. Rate 0.2 > 0.18 -> NO SWITCH
        should_switch = monitor.should_switch_strategy(ego_strength=0.9)
        assert should_switch is None

        # Low ego (0.1): threshold 0.42. Rate 0.2 < 0.42 -> SWITCH
        # Need an alternative for it to recommend
        monitor.strategies["mbrl"] = CognitiveStrategy(name="mbrl", success_count=10, failure_count=0)
        
        should_switch_low = monitor.should_switch_strategy(ego_strength=0.1)
        assert should_switch_low == "mbrl"
