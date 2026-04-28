from __future__ import annotations

import unittest
from village_sim.cognition.curriculum import AutonomousCurriculum, CurriculumItem


class TestAutonomousCurriculum(unittest.TestCase):
    def test_assess_gaps_from_failures(self):
        ac = AutonomousCurriculum()
        failures = [
            {"action": "gather_food", "outcome": "failure"},
            {"action": "craft_tool", "outcome": "failure"},
            {"action": "social_talk", "outcome": "failure"},
        ]
        gaps = ac.assess_gaps(failures, existing_rules=[])
        self.assertIn("gather_efficiency", gaps)
        self.assertIn("crafting_basics", gaps)
        self.assertIn("social_dynamics", gaps)

    def test_assess_gaps_no_failures(self):
        ac = AutonomousCurriculum()
        gaps = ac.assess_gaps([], [])
        self.assertEqual(gaps, [])

    def test_generate_curriculum(self):
        ac = AutonomousCurriculum()
        gaps = ["gather_efficiency", "spatial_navigation"]
        curriculum = ac.generate_curriculum(gaps)
        self.assertEqual(len(curriculum), 2)
        topics = [c.topic for c in curriculum]
        self.assertIn("gather_efficiency", topics)
        self.assertIn("spatial_navigation", topics)

    def test_generate_curriculum_respects_max_size(self):
        ac = AutonomousCurriculum()
        gaps = [
            "gather_efficiency",
            "social_dynamics",
            "spatial_navigation",
            "crafting_basics",
            "trust_building",
            "exploration_strategy",
            "causal_reasoning",
            "experiment_design",
        ]
        curriculum = ac.generate_curriculum(gaps)
        self.assertLessEqual(len(curriculum), AutonomousCurriculum.MAX_CURRICULUM_SIZE)

    def test_generate_curriculum_skips_completed(self):
        ac = AutonomousCurriculum()
        ac.completed_topics = ["gather_efficiency"]
        gaps = ["gather_efficiency", "spatial_navigation"]
        curriculum = ac.generate_curriculum(gaps)
        topics = [c.topic for c in curriculum]
        self.assertNotIn("gather_efficiency", topics)
        self.assertIn("spatial_navigation", topics)

    def test_update_progress_success(self):
        ac = AutonomousCurriculum()
        ac.generate_curriculum(["gather_efficiency"])
        ac.update_progress("gather_efficiency", success=True)
        item = ac.curriculum[0]
        self.assertEqual(item.progress, 0.25)
        self.assertFalse(item.completed)

    def test_update_progress_completion(self):
        ac = AutonomousCurriculum()
        ac.generate_curriculum(["gather_efficiency"])
        for _ in range(4):
            ac.update_progress("gather_efficiency", success=True)
        item = ac.curriculum[0]
        self.assertTrue(item.completed)
        self.assertIn("gather_efficiency", ac.completed_topics)
        self.assertEqual(ac.knowledge_estimates["gather_efficiency"], 1.0)

    def test_update_progress_failure(self):
        ac = AutonomousCurriculum()
        ac.generate_curriculum(["gather_efficiency"])
        ac.update_progress("gather_efficiency", success=True)
        ac.update_progress("gather_efficiency", success=False)
        item = ac.curriculum[0]
        self.assertEqual(item.progress, 0.15)

    def test_get_next_learning_objective(self):
        ac = AutonomousCurriculum()
        ac.generate_curriculum(["gather_efficiency", "crafting_basics"])
        next_obj = ac.get_next_learning_objective()
        self.assertIsNotNone(next_obj)
        # gather_efficiency has no prereqs, crafting_basics requires gather_efficiency
        self.assertEqual(next_obj.topic, "gather_efficiency")

    def test_get_next_learning_objective_with_prereqs(self):
        ac = AutonomousCurriculum()
        ac.generate_curriculum(["gather_efficiency", "crafting_basics"])
        ac.update_progress("gather_efficiency", success=True)
        ac.update_progress("gather_efficiency", success=True)
        ac.update_progress("gather_efficiency", success=True)
        ac.update_progress("gather_efficiency", success=True)
        self.assertIn("gather_efficiency", ac.completed_topics)
        next_obj = ac.get_next_learning_objective()
        self.assertEqual(next_obj.topic, "crafting_basics")

    def test_state_dict_roundtrip(self):
        ac = AutonomousCurriculum()
        ac.generate_curriculum(["gather_efficiency"])
        ac.update_progress("gather_efficiency", success=True)
        state = ac.state_dict()
        ac2 = AutonomousCurriculum()
        ac2.load_state_dict(state)
        self.assertEqual(len(ac2.curriculum), 1)
        self.assertEqual(ac2.curriculum[0].topic, "gather_efficiency")
        self.assertEqual(ac2.curriculum[0].progress, 0.25)
        self.assertEqual(ac2.completed_topics, [])


if __name__ == "__main__":
    unittest.main()
