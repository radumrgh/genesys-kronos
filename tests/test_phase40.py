from __future__ import annotations

import pytest

from village_sim.cognition.global_workspace import (
    CognitiveBid,
    CoalitionSelector,
    GlobalWorkspace,
)


class TestCognitiveBid:
    def test_score_computation(self):
        bid = CognitiveBid(
            module_name="htn",
            proposed_action="eat",
            confidence=0.8,
            utility_estimate=0.9,
            urgency=0.5,
        )
        expected = 0.9 * 0.4 + 0.8 * 0.3 + 0.5 * 0.3
        assert bid.score == pytest.approx(expected, abs=0.001)

    def test_clamping(self):
        bid = CognitiveBid(
            module_name="x",
            proposed_action="y",
            confidence=1.5,
            utility_estimate=0.5,
            urgency=-0.2,
        )
        assert bid.confidence == 1.0
        assert bid.urgency == 0.0


class TestCoalitionSelector:
    def test_select_top_three_different_modules(self):
        selector = CoalitionSelector()
        bids = [
            CognitiveBid("htn", "eat", 0.8, 0.9),
            CognitiveBid("htn", "rest", 0.7, 0.6),
            CognitiveBid("curiosity", "explore", 0.9, 0.8),
            CognitiveBid("reactive", "gather", 0.6, 0.7),
            CognitiveBid("curiosity", "investigate", 0.5, 0.5),
        ]
        coalition = selector.select(bids)
        assert len(coalition) <= 3
        modules = [b.module_name for b in coalition]
        assert len(modules) == len(set(modules))

    def test_ignition_detected(self):
        selector = CoalitionSelector()
        bids = [
            CognitiveBid("htn", "eat", 0.9, 1.0),
            CognitiveBid("curiosity", "rest", 0.5, 0.4),
        ]
        coalition = selector.select(bids)
        assert selector.is_ignition(coalition)

    def test_no_ignition_when_close(self):
        selector = CoalitionSelector()
        bids = [
            CognitiveBid("htn", "eat", 0.7, 0.8),
            CognitiveBid("curiosity", "rest", 0.6, 0.7),
        ]
        coalition = selector.select(bids)
        assert not selector.is_ignition(coalition)

    def test_empty_bids(self):
        selector = CoalitionSelector()
        assert selector.select([]) == []


class TestGlobalWorkspace:
    def test_run_cycle_with_no_bids(self):
        ws = GlobalWorkspace()
        result = ws.run_cycle()
        assert result["action"] is None
        assert result["coalition"] == []
        assert not result["ignition"]

    def test_run_cycle_selects_winner(self):
        ws = GlobalWorkspace()
        ws.submit_bid(CognitiveBid("htn", "eat", 0.8, 0.9))
        ws.submit_bid(CognitiveBid("curiosity", "explore", 0.6, 0.5))
        result = ws.run_cycle()
        assert result["winning_action"] == "eat"
        assert "htn" in result["coalition_modules"]

    def test_blackboard_cleared_after_cycle(self):
        ws = GlobalWorkspace()
        ws.submit_bid(CognitiveBid("htn", "eat", 0.8, 0.9))
        ws.run_cycle()
        assert ws.blackboard == []

    def test_tick_count_increments(self):
        ws = GlobalWorkspace()
        ws.submit_bid(CognitiveBid("htn", "eat", 0.8, 0.9))
        ws.run_cycle()
        assert ws.tick_count == 1
        ws.submit_bid(CognitiveBid("htn", "rest", 0.8, 0.9))
        ws.run_cycle()
        assert ws.tick_count == 2

    def test_get_active_modules(self):
        ws = GlobalWorkspace()
        ws.submit_bid(CognitiveBid("htn", "eat", 0.8, 0.9))
        ws.run_cycle()
        assert ws.get_active_modules() == ["htn"]
