from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CurriculumItem:
    """A single learning objective in an autonomous curriculum."""

    topic: str
    estimated_difficulty: float  # 0-1
    prerequisites: list[str] = field(default_factory=list)
    completed: bool = False
    progress: float = 0.0


class AutonomousCurriculum:
    """Tier 3: Autonomous curriculum generation.

    Agents identify their own knowledge gaps and design
    learning sequences to address them.
    """

    DIFFICULTY_GAP_THRESHOLD = 0.3
    MAX_CURRICULUM_SIZE = 8

    def __init__(self):
        self.curriculum: list[CurriculumItem] = []
        self.knowledge_estimates: dict[str, float] = {}  # topic -> estimated competence
        self.completed_topics: list[str] = []

    def assess_gaps(
        self,
        recent_failures: list[dict[str, Any]],
        existing_rules: list[str],
    ) -> list[str]:
        """Identify knowledge gaps from recent failures and missing rules."""
        gaps = set()
        for fail in recent_failures:
            action = fail.get("action", "")
            if "gather" in action and "gather_efficiency" not in existing_rules:
                gaps.add("gather_efficiency")
            if "social" in action and "social_dynamics" not in existing_rules:
                gaps.add("social_dynamics")
            if "explore" in action and "spatial_navigation" not in existing_rules:
                gaps.add("spatial_navigation")
            if "craft" in action and "crafting_basics" not in existing_rules:
                gaps.add("crafting_basics")
        return sorted(gaps)

    def generate_curriculum(self, gaps: list[str]) -> list[CurriculumItem]:
        """Create a structured learning plan from identified gaps."""
        topic_graph = {
            "gather_efficiency": {"difficulty": 0.3, "prereqs": []},
            "crafting_basics": {"difficulty": 0.4, "prereqs": ["gather_efficiency"]},
            "social_dynamics": {"difficulty": 0.5, "prereqs": []},
            "trust_building": {"difficulty": 0.6, "prereqs": ["social_dynamics"]},
            "spatial_navigation": {"difficulty": 0.4, "prereqs": []},
            "exploration_strategy": {
                "difficulty": 0.6,
                "prereqs": ["spatial_navigation"],
            },
            "causal_reasoning": {
                "difficulty": 0.7,
                "prereqs": ["exploration_strategy"],
            },
            "experiment_design": {"difficulty": 0.8, "prereqs": ["causal_reasoning"]},
        }

        new_items = []
        for gap in gaps:
            if gap in self.completed_topics or any(
                c.topic == gap for c in self.curriculum
            ):
                continue
            meta = topic_graph.get(gap, {"difficulty": 0.5, "prereqs": []})
            item = CurriculumItem(
                topic=gap,
                estimated_difficulty=meta["difficulty"],
                prerequisites=[
                    p for p in meta["prereqs"] if p not in self.completed_topics
                ],
            )
            new_items.append(item)

        # Sort by difficulty and prerequisite availability
        new_items.sort(key=lambda x: (len(x.prerequisites), x.estimated_difficulty))

        # Merge into existing curriculum, respecting max size
        for item in new_items:
            if len(self.curriculum) >= self.MAX_CURRICULUM_SIZE:
                break
            self.curriculum.append(item)

        return self.curriculum

    def update_progress(self, topic: str, success: bool) -> None:
        """Update progress on a curriculum item."""
        for item in self.curriculum:
            if item.topic == topic:
                if success:
                    item.progress = min(1.0, item.progress + 0.25)
                    if item.progress >= 1.0:
                        item.completed = True
                        self.completed_topics.append(topic)
                        self.knowledge_estimates[topic] = 1.0
                else:
                    item.progress = max(0.0, item.progress - 0.1)
                return

    def get_next_learning_objective(self) -> CurriculumItem | None:
        """Return the next item to focus on."""
        for item in self.curriculum:
            if item.completed:
                continue
            if all(p in self.completed_topics for p in item.prerequisites):
                return item
        return None

    def state_dict(self) -> dict:
        return {
            "curriculum": [
                {
                    "topic": c.topic,
                    "difficulty": c.estimated_difficulty,
                    "prerequisites": c.prerequisites,
                    "completed": c.completed,
                    "progress": c.progress,
                }
                for c in self.curriculum
            ],
            "completed_topics": self.completed_topics,
            "knowledge_estimates": self.knowledge_estimates,
        }

    def load_state_dict(self, state: dict) -> None:
        self.curriculum = []
        for c in state.get("curriculum", []):
            item = CurriculumItem(
                topic=c["topic"],
                estimated_difficulty=c["difficulty"],
                prerequisites=c.get("prerequisites", []),
                completed=c.get("completed", False),
                progress=c.get("progress", 0.0),
            )
            self.curriculum.append(item)
        self.completed_topics = state.get("completed_topics", [])
        self.knowledge_estimates = state.get("knowledge_estimates", {})
