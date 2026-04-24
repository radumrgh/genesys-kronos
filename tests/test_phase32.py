from __future__ import annotations

import pytest

from village_sim.cognition.causal import CausalEngine, CausalLink


class TestCausalEngine:
    def test_observe_strengthens_link(self):
        engine = CausalEngine()
        engine.observe("eat", "success")
        engine.observe("eat", "success")
        engine.observe("eat", "success")
        link = engine.causal_links["eat"]["success"]
        # First observation creates link with default strength 0.5
        # Subsequent observations call strengthen() (evidence_count += 1)
        # After 3 observes: evidence_count=2, strength=0.3+2*0.1=0.5
        assert link.strength == pytest.approx(0.5, rel=0.01)
        assert link.evidence_count == 2

    def test_interventional_observation_gets_higher_weight(self):
        engine = CausalEngine()
        engine.observe("eat", "success", is_interventional=False)
        engine.observe("eat", "success", is_interventional=True)
        link = engine.causal_links["eat"]["success"]
        # 1 observational + 1 interventional (counts as 3x effective)
        # effective_count = 2 + 2*1 = 4
        # strength = min(1.0, 0.3 + 4*0.1) = 0.7
        assert link.interventional_count == 1
        assert link.strength > 0.5

    def test_dag_built_from_observations(self):
        engine = CausalEngine()
        engine.observe("A", "B")
        engine.observe("B", "C")
        assert "B" in engine.causal_dag["A"]
        assert "C" in engine.causal_dag["B"]

    def test_build_dag_from_neural(self):
        engine = CausalEngine()
        neural_graph = {
            ("hunger", "energy"): 0.5,
            ("fatigue", "energy"): 0.3,
        }
        engine.build_dag_from_neural(neural_graph)
        assert "energy" in engine.causal_dag["hunger"]
        assert "energy" in engine.causal_dag["fatigue"]
        # Should also create symbolic links
        assert "energy" in engine.causal_links.get("hunger", {})

    def test_do_with_symbolic_fallback(self):
        engine = CausalEngine()
        engine.observe("move", "failure_move")
        engine.observe("move", "failure")
        result = engine.do("move")
        assert result is not None
        assert "delta_fear" in result

    def test_infer_interventional_effect_no_confounding(self):
        engine = CausalEngine()
        engine.observe("eat", "success")
        engine.observe("eat", "success")
        engine.observe("eat", "success")
        # No other links, so no backdoor path
        estimate = engine.infer_interventional_effect("eat", "success")
        assert estimate is not None
        # No confounding, so interventional = observational (0.5)
        assert estimate == pytest.approx(0.5, rel=0.01)

    def test_infer_interventional_effect_with_confounding(self):
        engine = CausalEngine()
        engine.observe("eat", "success")
        engine.observe("hunger", "eat")
        engine.observe("hunger", "success")
        # Now there's a backdoor path: eat <- hunger -> success
        estimate = engine.infer_interventional_effect("eat", "success")
        assert estimate is not None
        # Should be adjusted down due to confounding
        obs_strength = engine.causal_links["eat"]["success"].strength
        assert estimate < obs_strength

    def test_interventional_cache(self):
        engine = CausalEngine()
        engine.observe("eat", "success")
        estimate1 = engine.infer_interventional_effect("eat", "success")
        estimate2 = engine.infer_interventional_effect("eat", "success")
        assert estimate1 == estimate2
        engine.clear_interventional_cache()
        assert len(engine._interventional_estimates) == 0

    def test_record_outcome_interventional(self):
        engine = CausalEngine()
        engine.record_outcome("eat", 0.5, is_interventional=True)
        # record_outcome creates 2 links: success and success_eat
        link = engine.causal_links["eat"]["success"]
        assert link.interventional_count >= 1

    def test_merge_links_updates_dag(self):
        engine = CausalEngine()
        engine.observe("A", "X")
        engine.observe("B", "Y")
        engine.causal_dag["A"].add("Z")
        engine.causal_dag["B"].add("W")
        engine.merge_links("A", "B")
        assert "B" not in engine.causal_dag
        assert "Z" in engine.causal_dag["A"]
        assert "W" in engine.causal_dag["A"]
        assert len(engine._interventional_estimates) == 0  # cache cleared
