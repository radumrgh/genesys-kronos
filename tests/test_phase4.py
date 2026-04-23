from __future__ import annotations

import pytest

from village_sim.agents.social_network import SocialNetworkGraph
from village_sim.agents.social_network_builder import SocialNetworkBuilder
from village_sim.cognition.recursive_tom import RecursiveTheoryOfMind


# ---------------------------------------------------------------------------
# Social Network Graph
# ---------------------------------------------------------------------------


class TestSocialNetworkGraph:
    def test_add_edge_and_lookup(self):
        g = SocialNetworkGraph()
        g.add_edge("a1", "a2", "trust", 0.8)
        edge = g.get_edge("a1", "a2")
        assert edge is not None
        assert edge.weight == 0.8
        assert edge.edge_type == "trust"

    def test_pagerank_basic(self):
        g = SocialNetworkGraph()
        g.add_edge("a1", "a2", "trust", 1.0)
        g.add_edge("a2", "a1", "trust", 1.0)
        pr = g.compute_pagerank()
        assert "a1" in pr
        assert "a2" in pr
        assert pr["a1"] > 0.0
        assert pr["a2"] > 0.0

    def test_communities_two_groups(self):
        g = SocialNetworkGraph()
        # Group 1: a1, a2 tightly connected
        g.add_edge("a1", "a2", "trust", 1.0)
        g.add_edge("a2", "a1", "trust", 1.0)
        # Group 2: a3, a4 tightly connected
        g.add_edge("a3", "a4", "trust", 1.0)
        g.add_edge("a4", "a3", "trust", 1.0)
        communities = g.detect_communities()
        # a1 and a2 should be in same community
        assert communities["a1"] == communities["a2"]
        # a3 and a4 should be in same community
        assert communities["a3"] == communities["a4"]
        # Groups should be different
        assert communities["a1"] != communities["a3"]

    def test_clustering_coefficient_triangle(self):
        g = SocialNetworkGraph()
        g.add_edge("a1", "a2", "trust", 1.0)
        g.add_edge("a2", "a3", "trust", 1.0)
        g.add_edge("a3", "a1", "trust", 1.0)
        cc = g.clustering_coefficient("a1")
        assert cc == 1.0  # fully connected triangle

    def test_degree_centrality(self):
        g = SocialNetworkGraph()
        g.add_edge("a1", "a2", "trust", 1.0)
        g.add_edge("a2", "a1", "trust", 1.0)
        g.add_edge("a1", "a3", "trust", 1.0)
        assert g.degree_centrality("a1") == 3
        assert g.degree_centrality("a2") == 2

    def test_remove_edge(self):
        g = SocialNetworkGraph()
        g.add_edge("a1", "a2", "trust", 1.0)
        g.remove_edge("a1", "a2")
        assert g.get_edge("a1", "a2") is None


# ---------------------------------------------------------------------------
# Social Network Builder
# ---------------------------------------------------------------------------


class MockAgentRel:
    def __init__(self, agent_id, alive=True):
        self.agent_id = agent_id
        self.is_alive = alive
        self.trust = {}
        self.attachment = {}
        self.resentment = {}
        self.mental_models = {}


class TestSocialNetworkBuilder:
    def test_rebuild_creates_edges(self):
        a1 = MockAgentRel("a1")
        a1.trust = {"a2": 0.8}
        a1.attachment = {"a2": 0.5}
        a2 = MockAgentRel("a2")
        a2.trust = {"a1": 0.6}

        g = SocialNetworkGraph()
        SocialNetworkBuilder.rebuild([a1, a2], g)

        assert g.get_edge("a1", "a2") is not None
        assert g.get_edge("a2", "a1") is not None
        assert g.degree_centrality("a1") > 0

    def test_skips_dead_agents(self):
        a1 = MockAgentRel("a1", alive=True)
        a1.trust = {"a2": 0.8}
        a2 = MockAgentRel("a2", alive=False)
        a2.trust = {"a1": 0.6}

        g = SocialNetworkGraph()
        SocialNetworkBuilder.rebuild([a1, a2], g)
        assert g.get_edge("a2", "a1") is None


# ---------------------------------------------------------------------------
# Recursive Theory of Mind
# ---------------------------------------------------------------------------


class MockAgentTOM:
    def __init__(self):
        self.agent_id = "a1"
        self.name = "Alice"
        self.mental_models = {}
        self.trust = {}
        self.resentment = {}
        self.last_action = "talk"
        self.energy = 0.5


class TestRecursiveTheoryOfMind:
    def test_simulate_negotiation_high_trust(self):
        agent = MockAgentTOM()
        agent.mental_models["a2"] = {
            "perceived_reliability": 0.9,
            "apparent_goal": "food",
        }
        offer = {"value": 0.8, "target_need": "food", "item": "food", "quantity": 2}
        result = RecursiveTheoryOfMind.simulate_negotiation(agent, "a2", offer, depth=2)
        assert result["accept_prob"] > 0.5

    def test_simulate_negotiation_low_trust(self):
        agent = MockAgentTOM()
        agent.mental_models["a2"] = {
            "perceived_reliability": 0.1,
            "apparent_goal": "food",
        }
        offer = {"value": 0.1, "target_need": "wood", "item": "food", "quantity": 1}
        result = RecursiveTheoryOfMind.simulate_negotiation(agent, "a2", offer, depth=2)
        assert result["accept_prob"] < 0.6

    def test_simulate_deception(self):
        agent = MockAgentTOM()
        agent.mental_models["a2"] = {
            "perceived_reliability": 0.2,
            "suspicion": 0.8,
        }
        result = RecursiveTheoryOfMind.simulate_deception(agent, "a2", "lie", depth=2)
        assert result["detect_prob"] > result["adopt_prob"]

    def test_simulate_alliance_formation(self):
        agent = MockAgentTOM()
        agent.mental_models["a2"] = {
            "perceived_reliability": 0.8,
            "perceived_power": 0.7,
        }
        result = RecursiveTheoryOfMind.simulate_alliance_formation(agent, "a2", depth=2)
        assert result["net_value"] > 0.0

    def test_update_recursive_model(self):
        agent = MockAgentTOM()
        RecursiveTheoryOfMind.update_recursive_model(agent, "a2", "trade", "success")
        mm = agent.mental_models["a2"]
        assert "model_of_us" in mm
        assert mm["model_of_us"]["trust"] > 0.5

    def test_depth_zero_returns_neutral(self):
        agent = MockAgentTOM()
        result = RecursiveTheoryOfMind.simulate_negotiation(agent, "a2", {}, depth=0)
        assert result["accept_prob"] == 0.5
