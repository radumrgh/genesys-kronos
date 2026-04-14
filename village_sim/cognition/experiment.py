from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from village_sim.agents import AgentState


CRAFTING_RECIPES = {
    ("stone", "wood"): {"tool": 1, "desc": "Axe - useful tool"},
    ("food", "food"): {"medicine": 1, "desc": "Extra food"},
    ("coins", "coins"): {"artifact": 1, "desc": "Polished coins"},
    ("wood", "wood"): {"tool": 1, "desc": "Wooden tool"},
    ("stone", "stone"): {"tool": 1, "desc": "Sharp stone"},
    ("food", "stone"): {"medicine": 1, "desc": "Stone meal"},
    ("coins", "stone"): {"medicine": 1, "desc": "Stone offering"},
    ("wood", "food"): {"medicine": 1, "desc": "Cooked food"},
    ("food", "herb"): {"medicine": 1, "desc": "Herbal remedy"},
    ("stone", "herb"): {"tool": 1, "desc": "Stone mortar"},
}


@dataclass
class Recipe:
    id: str
    inputs: tuple[str, ...]
    outputs: dict[str, int]
    description: str
    discovered: bool = False


@dataclass
class Experiment:
    id: str
    inputs: list[str]
    expected_outputs: Optional[dict[str, int]] = None
    result: Optional[dict[str, int]] = None
    success: bool = False
    knowledge_gained: float = 0.0


class ExperimentEngine:
    """Level 9: Scientific Method & Hypothesis Testing.

    Agents don't just imitate - they experiment with combinations
    and discover new recipes through systematic testing.
    """

    def __init__(self, rng: random.Random, discover_chance: float = 0.05) -> None:
        self.rng = rng
        self.discover_chance = discover_chance
        self.discovered_recipes: dict[str, Recipe] = {}
        self.completed_experiments: list[Experiment] = []

    def get_available_items(self, agent: "AgentState") -> list[str]:
        """Get list of items agent has that can be experimented with."""
        items = []
        inventory = agent.inventory

        for item, count in inventory.items():
            if count > 0:
                items.append(item)

        if agent.energy < 0.3:
            items.clear()

        return items

    def suggest_combination(self, agent: "AgentState") -> Optional[tuple[str, str]]:
        """Suggest two items to combine for experimentation."""
        available = self.get_available_items(agent)

        if len(available) < 2:
            return None

        item1 = self.rng.choice(available)
        item2 = self.rng.choice([i for i in available if i != item1])

        return (item1, item2)

    def attempt_experiment(
        self, agent: "AgentState", item1: str, item2: str, tick: int = 0
    ) -> Experiment:
        """Run experiment combining two items."""
        exp_id = f"exp_{item1}_{item2}_{tick}"

        combo_key = tuple(sorted([item1, item2]))

        if combo_key in CRAFTING_RECIPES:
            known_result = CRAFTING_RECIPES[combo_key]
            recipe_id = f"{item1}+{item2}"
            self.discovered_recipes[recipe_id] = Recipe(
                id=recipe_id,
                inputs=combo_key,
                outputs=known_result,
                description=known_result.get("desc", ""),
                discovered=True,
            )
            experiment = Experiment(
                id=exp_id,
                inputs=[item1, item2],
                expected_outputs=known_result,
                result=known_result,
                success=True,
                knowledge_gained=0.3,
            )
        else:
            if self.rng.random() < self.discover_chance:
                random_outputs = self._generate_random_output()
                experiment = Experiment(
                    id=exp_id,
                    inputs=[item1, item2],
                    result=random_outputs,
                    success=True,
                    knowledge_gained=0.1,
                )
            else:
                experiment = Experiment(
                    id=exp_id,
                    inputs=[item1, item2],
                    result={},
                    success=False,
                    knowledge_gained=0.02,
                )

        self.completed_experiments.append(experiment)
        return experiment

    def _generate_random_output(self) -> dict[str, int]:
        """Generate random useful output for discovery."""
        random_outputs = self.rng.choice(
            [
                {"ash": 1, "desc": "Waste from failed experiment"},
                {"stone": 1, "desc": "Crushed remnants"},
                {"nothing": 0, "desc": "Complete failure"},
            ]
        )
        return random_outputs

    def get_discovered_recipes(self) -> dict[str, Recipe]:
        """Return all discovered crafting recipes."""
        return self.discovered_recipes

    def has_required_inputs(
        self, inputs: tuple[str, ...] | list[str], agent: "AgentState"
    ) -> bool:
        """Check whether the agent can pay every input, including duplicates."""
        counts = Counter(inputs)
        for item, required in counts.items():
            if agent.inventory.get(item, 0) < required:
                return False
        return True

    def consume_inputs(
        self, agent: "AgentState", inputs: tuple[str, ...] | list[str]
    ) -> None:
        """Consume every required input, preserving duplicate counts."""
        for item, required in Counter(inputs).items():
            remaining = agent.inventory.get(item, 0) - required
            if remaining > 0:
                agent.inventory[item] = remaining
            else:
                agent.inventory.pop(item, None)

    def apply_experiment_results(
        self, agent: "AgentState", experiment: Experiment
    ) -> dict[str, int]:
        """Apply experiment results to agent inventory."""
        if not experiment.result:
            return {}

        if not self.has_required_inputs(experiment.inputs, agent):
            return {}

        self.consume_inputs(agent, experiment.inputs)

        if experiment.success:
            for output_item, count in experiment.result.items():
                if output_item not in ["desc"]:
                    agent.inventory[output_item] = (
                        agent.inventory.get(output_item, 0) + count
                    )

        return experiment.result

    def can_craft(self, recipe: Recipe, agent: "AgentState") -> bool:
        """Check if agent has required items to craft."""
        return self.has_required_inputs(recipe.inputs, agent)
