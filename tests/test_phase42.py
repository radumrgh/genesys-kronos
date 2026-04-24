from __future__ import annotations

import pytest

from village_sim.cognition.narrative_identity import NarrativeSelf, IdentityInfluence
from village_sim.cognition.experiment_designer import (
    ExperimentDesigner,
    ExperimentalDesign,
)
from village_sim.cognition.meta_reasoner import MetaReasoner, ProblemType


class TestNarrativeSelf:
    def test_add_event_updates_traits(self):
        ns = NarrativeSelf()
        ns.add_event(1, "eat", "I ate and felt good", 0.8)
        assert len(ns.events) == 1
        assert "optimism" in ns.identity_traits

    def test_identity_summary_optimist(self):
        ns = NarrativeSelf()
        for i in range(10):
            ns.add_event(i, "eat", "good", 0.8)
        summary = ns.get_identity_summary()
        assert "optimist" in summary

    def test_identity_summary_pessimist(self):
        ns = NarrativeSelf()
        for i in range(10):
            ns.add_event(i, "fight", "bad", -0.8)
        summary = ns.get_identity_summary()
        assert "pessimist" in summary

    def test_max_events_respected(self):
        ns = NarrativeSelf(max_events=3)
        for i in range(5):
            ns.add_event(i, "x", "y", 0.0)
        assert len(ns.events) == 3

    def test_state_dict_roundtrip(self):
        ns = NarrativeSelf()
        ns.add_event(1, "eat", "good", 0.5)
        state = ns.state_dict()
        ns2 = NarrativeSelf()
        ns2.load_state_dict(state)
        assert len(ns2.events) == 1
        assert ns2.identity_traits == ns.identity_traits


class TestIdentityInfluence:
    def test_explorer_boosts_curiosity(self):
        class FakeAgent:
            def __init__(self):
                self.narrative_self = NarrativeSelf()
                for i in range(10):
                    self.narrative_self.add_event(i, f"event_{i}", "x", 0.1)

        agent = FakeAgent()
        biases = IdentityInfluence.apply(agent)
        assert biases.get("curiosity", 0.0) > 0.0

    def test_no_narrative_returns_empty(self):
        class FakeAgent:
            pass

        agent = FakeAgent()
        assert IdentityInfluence.apply(agent) == {}


class TestExperimentDesigner:
    def test_design_from_hypothesis(self):
        ed = ExperimentDesigner()
        design = ed.design_from_hypothesis("fire causes warmth", {"location": "camp"})
        assert design is not None
        assert design.hypothesis == "fire causes warmth"
        assert design.status == "pending"

    def test_design_none_for_empty_hypothesis(self):
        ed = ExperimentDesigner()
        assert ed.design_from_hypothesis("", {}) is None

    def test_experiment_lifecycle(self):
        ed = ExperimentDesigner()
        design = ed.design_from_hypothesis("X causes Y", {})
        ed.start_experiment(design)
        assert design.status == "running"
        ed.record_outcome(design, "a", {"hunger": 0.5})
        ed.record_outcome(design, "b", {"hunger": 0.6})
        result = ed.compare(design)
        assert result is not None
        assert "diffs" in result

    def test_complete_changes_status(self):
        ed = ExperimentDesigner()
        design = ed.design_from_hypothesis("X causes Y", {})
        ed.start_experiment(design)
        ed.record_outcome(design, "a", {"hunger": 0.5})
        ed.record_outcome(design, "b", {"hunger": 0.6})
        ed.complete(design)
        assert design.status == "completed"

    def test_state_dict_roundtrip(self):
        ed = ExperimentDesigner()
        ed.design_from_hypothesis("X causes Y", {})
        state = ed.state_dict()
        ed2 = ExperimentDesigner()
        ed2.load_state_dict(state)
        assert len(ed2.designs) == 1
        assert ed2.designs[0].hypothesis == "X causes Y"


class TestMetaReasoner:
    def test_classify_exploitation_when_hungry(self):
        mr = MetaReasoner()
        problem = mr.classify(
            {"hunger": 0.9, "fatigue": 0.1, "fear": 0.1, "curiosity": 0.1},
            {"nearby_agent_count": 0, "active_hypothesis": False},
        )
        assert problem == ProblemType.EXPLOITATION

    def test_classify_social_dilemma(self):
        mr = MetaReasoner()
        problem = mr.classify(
            {"hunger": 0.3, "fatigue": 0.2, "fear": 0.1, "curiosity": 0.4},
            {"nearby_agent_count": 3, "active_hypothesis": False},
        )
        assert problem == ProblemType.SOCIAL_DILEMMA

    def test_select_strategy_returns_string(self):
        mr = MetaReasoner()
        strategy = mr.select_strategy(ProblemType.EXPLOITATION)
        assert strategy in MetaReasoner.STRATEGIES

    def test_record_and_assess(self):
        mr = MetaReasoner()
        mr.record_outcome("htn", True)
        mr.record_outcome("htn", False)
        conf = mr.assess_confidence("htn")
        assert conf == 0.5

    def test_make_bid_structure(self):
        mr = MetaReasoner()
        bid = mr.make_bid(
            {"hunger": 0.5, "fatigue": 0.5, "fear": 0.1, "curiosity": 0.6},
            {"nearby_agent_count": 0, "active_hypothesis": True},
        )
        assert bid["module_name"] == "meta_reasoner"
        assert "recommended_strategy" in bid["metadata"]

    def test_state_dict_roundtrip(self):
        mr = MetaReasoner()
        mr.record_outcome("htn", True)
        state = mr.state_dict()
        mr2 = MetaReasoner()
        mr2.load_state_dict(state)
        assert mr2.assess_confidence("htn") == 1.0
