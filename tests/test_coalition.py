from __future__ import annotations

import unittest
from village_sim.cognition.coalition import CoalitionNegotiator, Alliance


class TestCoalitionNegotiator(unittest.TestCase):
    def test_propose_alliance_low_trust(self):
        cn = CoalitionNegotiator()
        result = cn.propose_alliance("a1", "a2", {"no_attack_members": True}, trust=0.2)
        self.assertIsNone(result)

    def test_propose_alliance_success(self):
        cn = CoalitionNegotiator()
        alliance = cn.propose_alliance(
            "a1", "a2", {"no_attack_members": True, "share_food": True}, trust=0.6
        )
        self.assertIsNotNone(alliance)
        self.assertEqual(alliance.members, ["a1", "a2"])
        self.assertTrue(alliance.active)
        self.assertEqual(alliance.trust_pool, 0.6)

    def test_evaluate_defection_attack(self):
        cn = CoalitionNegotiator()
        a = cn.propose_alliance("a1", "a2", {"no_attack_members": True}, trust=0.6)
        violated = cn.evaluate_defection(a, "a1", "attack", {"target_agent_id": "a2"})
        self.assertTrue(violated)
        self.assertEqual(len(a.violations), 1)
        self.assertLess(a.trust_pool, 0.6)

    def test_evaluate_defection_non_member_attack(self):
        cn = CoalitionNegotiator()
        a = cn.propose_alliance("a1", "a2", {"no_attack_members": True}, trust=0.6)
        violated = cn.evaluate_defection(a, "a1", "attack", {"target_agent_id": "a3"})
        self.assertFalse(violated)

    def test_trust_pool_dissolves_alliance(self):
        cn = CoalitionNegotiator()
        a = cn.propose_alliance("a1", "a2", {"no_attack_members": True}, trust=0.6)
        self.assertIsNotNone(a)
        # Multiple violations to drop trust below threshold
        for _ in range(5):
            cn.evaluate_defection(a, "a1", "attack", {"target_agent_id": "a2"})
        self.assertFalse(a.active)

    def test_distribute_benefits(self):
        cn = CoalitionNegotiator()
        a = cn.propose_alliance("a1", "a2", {}, trust=0.6)
        benefits = cn.distribute_benefits(a, {"food": 10, "gold": 4})
        self.assertEqual(benefits["a1"], {"food": 5.0, "gold": 2.0})
        self.assertEqual(benefits["a2"], {"food": 5.0, "gold": 2.0})

    def test_distribute_benefits_inactive(self):
        cn = CoalitionNegotiator()
        a = cn.propose_alliance("a1", "a2", {}, trust=0.6)
        a.active = False
        self.assertEqual(cn.distribute_benefits(a, {"food": 10}), {})

    def test_get_active_alliances_for(self):
        cn = CoalitionNegotiator()
        cn.propose_alliance("a1", "a2", {}, trust=0.6)
        cn.propose_alliance("a1", "a3", {}, trust=0.6)
        active = cn.get_active_alliances_for("a1")
        self.assertEqual(len(active), 2)

    def test_state_dict_roundtrip(self):
        cn = CoalitionNegotiator()
        cn.propose_alliance("a1", "a2", {"no_attack_members": True}, trust=0.6)
        state = cn.state_dict()
        cn2 = CoalitionNegotiator()
        cn2.load_state_dict(state)
        self.assertEqual(len(cn2.alliances), 1)
        a = list(cn2.alliances.values())[0]
        self.assertEqual(a.members, ["a1", "a2"])
        self.assertEqual(a.terms, {"no_attack_members": True})


if __name__ == "__main__":
    unittest.main()
