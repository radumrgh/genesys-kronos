from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class CraftingRecipe:
    name: str
    inputs: Dict[str, int] = field(default_factory=dict)
    output: str = ""
    discovered: bool = False


class RecipeDatabase:
    """Database of crafting recipes with discovery mechanics."""

    # Base material list for generating recipes
    _MATERIALS = [
        "wood",
        "stick",
        "stone",
        "iron_ingot",
        "gold_ingot",
        "diamond",
        "coal",
        "string",
        "leather",
        "cloth",
        "sand",
        "glass",
        "clay",
        "brick",
        "obsidian",
        "flint",
        "bone",
        "feather",
        "paper",
        "sugar_cane",
        "wheat",
        "bread",
        "apple",
        "carrot",
        "potato",
        "melon",
        "pumpkin",
        "egg",
        "milk",
        "fish",
        "meat",
        "chicken",
        "wool",
        "dye_red",
        "dye_blue",
        "dye_green",
        "dye_yellow",
        "redstone",
        "lapis",
        "emerald",
        "quartz",
        "glowstone",
    ]

    _TOOLS = [
        "pickaxe",
        "axe",
        "shovel",
        "hoe",
        "sword",
        "bow",
        "shears",
        "fishing_rod",
        "bucket",
        "flint_and_steel",
        "compass",
        "clock",
        "map",
        "spyglass",
        "brush",
        "shield",
        "helmet",
        "chestplate",
        "leggings",
        "boots",
        "torch",
        "ladder",
        "door",
        "trapdoor",
        "fence",
        "boat",
        "minecart",
        "rail",
        "bed",
        "bookshelf",
        "chest",
        "furnace",
        "crafting_table",
        "anvil",
        "enchanting_table",
        "piston",
        "dispenser",
        "hopper",
        "observer",
        "repeater",
        "comparator",
        "note_block",
        "jukebox",
        "beehive",
        "campfire",
        "lantern",
        "soul_torch",
        "end_rod",
        "chain",
        "iron_bars",
    ]

    def __init__(self, seed: int = 42):
        self.recipes: List[CraftingRecipe] = []
        self._rng = random.Random(seed)
        self._build_recipes()

    def _build_recipes(self):
        """Generate a rich set of crafting recipes procedurally."""
        rng = self._rng

        # Tool recipes (wood/stone/iron/gold/diamond tiers)
        for tool_base in ["pickaxe", "axe", "shovel", "hoe", "sword"]:
            for material, mat_name in [
                ("wood", "wood"),
                ("stone", "stone"),
                ("iron_ingot", "iron"),
                ("gold_ingot", "gold"),
                ("diamond", "diamond"),
            ]:
                if tool_base in ("pickaxe", "axe", "sword"):
                    inputs = {material: 3, "stick": 2}
                else:
                    inputs = {material: 2, "stick": 2}
                self.recipes.append(
                    CraftingRecipe(
                        name=f"{mat_name}_{tool_base}",
                        inputs=inputs,
                        output=f"{mat_name}_{tool_base}",
                    )
                )

        # Armor recipes
        for armor in ["helmet", "chestplate", "leggings", "boots"]:
            for material, mat_name in [
                ("leather", "leather"),
                ("iron_ingot", "iron"),
                ("gold_ingot", "gold"),
                ("diamond", "diamond"),
            ]:
                counts = {"helmet": 5, "chestplate": 8, "leggings": 7, "boots": 4}
                self.recipes.append(
                    CraftingRecipe(
                        name=f"{mat_name}_{armor}",
                        inputs={material: counts[armor]},
                        output=f"{mat_name}_{armor}",
                    )
                )

        # Utility recipes
        utility = [
            ("stick", {"wood": 2}),
            ("torch", {"coal": 1, "stick": 1}),
            ("ladder", {"stick": 7}),
            ("fence", {"wood": 4, "stick": 2}),
            ("door", {"wood": 6}),
            ("trapdoor", {"wood": 6}),
            ("boat", {"wood": 5}),
            ("chest", {"wood": 8}),
            ("furnace", {"stone": 8}),
            ("crafting_table", {"wood": 4}),
            ("bed", {"wood": 3, "wool": 3}),
            ("bookshelf", {"wood": 6, "paper": 3}),
            ("anvil", {"iron_ingot": 31}),
            ("bucket", {"iron_ingot": 3}),
            ("shears", {"iron_ingot": 2}),
            ("flint_and_steel", {"flint": 1, "iron_ingot": 1}),
            ("compass", {"iron_ingot": 4, "redstone": 1}),
            ("clock", {"gold_ingot": 4, "redstone": 1}),
            ("bow", {"stick": 3, "string": 3}),
            ("fishing_rod", {"stick": 3, "string": 2}),
            ("map", {"paper": 8, "compass": 1}),
            ("piston", {"wood": 3, "stone": 4, "iron_ingot": 1, "redstone": 1}),
            ("dispenser", {"stone": 7, "bow": 1, "redstone": 1}),
            ("hopper", {"iron_ingot": 5, "chest": 1}),
            ("observer", {"stone": 6, "redstone": 2, "quartz": 1}),
            ("repeater", {"stone": 3, "redstone": 2, "torch": 1}),
            ("comparator", {"stone": 3, "redstone": 3, "quartz": 1, "torch": 1}),
            ("note_block", {"wood": 8, "redstone": 1}),
            ("jukebox", {"wood": 8, "diamond": 1}),
            ("campfire", {"stick": 3, "coal": 1, "wood": 3}),
            ("lantern", {"iron_ingot": 8, "torch": 1}),
            ("soul_torch", {"coal": 1, "stick": 1, "sand": 1}),
            ("beehive", {"wood": 6, "honeycomb": 3}),
            ("shield", {"wood": 6, "iron_ingot": 1}),
            ("iron_bars", {"iron_ingot": 6}),
            ("chain", {"iron_ingot": 2, "iron_nugget": 1}),
            ("glass_bottle", {"glass": 3}),
            ("bucket_milk", {"bucket": 1, "milk": 1}),
            ("bread", {"wheat": 3}),
            ("cake", {"milk": 3, "sugar_cane": 2, "egg": 1, "wheat": 3}),
            ("cookie", {"wheat": 2, "cocoa": 1}),
            ("pumpkin_pie", {"pumpkin": 1, "egg": 1, "sugar_cane": 1}),
            ("mushroom_stew", {"red_mushroom": 1, "brown_mushroom": 1, "bowl": 1}),
            (
                "rabbit_stew",
                {
                    "cooked_rabbit": 1,
                    "carrot": 1,
                    "potato": 1,
                    "mushroom": 1,
                    "bowl": 1,
                },
            ),
            ("beetroot_soup", {"beetroot": 6, "bowl": 1}),
            ("golden_apple", {"apple": 1, "gold_ingot": 8}),
            ("glistering_melon", {"melon": 1, "gold_nugget": 8}),
            ("sugar", {"sugar_cane": 1}),
            ("paper", {"sugar_cane": 3}),
            ("book", {"paper": 3, "leather": 1}),
            ("item_frame", {"stick": 8, "leather": 1}),
            ("painting", {"stick": 8, "wool": 1}),
            ("armor_stand", {"stick": 6, "stone": 1}),
            ("flower_pot", {"brick": 3}),
            ("brick_block", {"brick": 4}),
            ("glass_pane", {"glass": 6}),
            ("dye_black", {"ink_sac": 1}),
            ("enchanted_book", {"book": 1, "lapis": 3, "experience": 30}),
        ]

        for output, inputs in utility:
            self.recipes.append(
                CraftingRecipe(name=output, inputs=inputs, output=output)
            )

        # Additional filler recipes to hit >= 100
        filler_outputs = self._TOOLS[len(utility) :] + [
            "redstone_torch",
            "lever",
            "tripwire_hook",
            "daylight_detector",
            "redstone_lamp",
            "dropper",
            "trapped_chest",
            "weighted_pressure_plate",
            "stone_button",
            "wooden_button",
            "pressure_plate",
            "detector_rail",
            "activator_rail",
            "powered_rail",
            "tnt",
            "lead",
            "name_tag",
            "saddle",
            "carrot_on_a_stick",
            "warped_fungus_on_a_stick",
            "brush",
            "spyglass",
            "bundle",
            "recovery_compass",
            "disc_fragment",
            "echo_shard",
            "goat_horn",
            "music_disc_13",
            "music_disc_cat",
            "music_disc_blocks",
            "music_disc_chirp",
            "music_disc_far",
            "music_disc_mall",
            "music_disc_mellohi",
            "music_disc_stal",
            "music_disc_strad",
            "music_disc_ward",
            "music_disc_11",
            "music_disc_wait",
            "music_disc_otherside",
            "music_disc_5",
            "music_disc_pigstep",
            "music_disc_relic",
            "ominous_bottle",
            "ominous_trial_key",
            "trial_key",
            "wind_charge",
            "mace",
            "bogged_spawn_egg",
            "breeze_spawn_egg",
            "camel_spawn_egg",
            "ender_pearl",
            "ender_eye",
            "blaze_rod",
            "blaze_powder",
            "magma_cream",
            "fermented_spider_eye",
            "glistering_melon_slice",
            "golden_carrot",
            "rabbit_foot",
            "rabbit_hide",
            "leather",
            "cooked_beef",
            "cooked_porkchop",
            "cooked_chicken",
            "cooked_mutton",
        ]

        idx = 0
        while len(self.recipes) < 120 and idx < len(filler_outputs):
            out = filler_outputs[idx]
            # Pick 1-3 random materials as inputs
            num_inputs = rng.randint(1, 3)
            inputs = {}
            for _ in range(num_inputs):
                mat = rng.choice(self._MATERIALS)
                inputs[mat] = inputs.get(mat, 0) + rng.randint(1, 4)
            self.recipes.append(CraftingRecipe(name=out, inputs=inputs, output=out))
            idx += 1

    def can_craft(
        self,
        recipe: CraftingRecipe,
        inventory: Dict[str, int],
        allow_undiscovered: bool = False,
    ) -> bool:
        if not recipe.discovered and not allow_undiscovered:
            return False
        for item, needed in recipe.inputs.items():
            if inventory.get(item, 0) < needed:
                return False
        return True

    def craft(self, recipe: CraftingRecipe, inventory: Dict[str, int]) -> bool:
        if not self.can_craft(recipe, inventory):
            return False
        for item, needed in recipe.inputs.items():
            inventory[item] -= needed
            if inventory[item] <= 0:
                del inventory[item]
        inventory[recipe.output] = inventory.get(recipe.output, 0) + 1
        return True

    def get_by_output(self, output: str) -> List[CraftingRecipe]:
        return [r for r in self.recipes if r.output == output]

    def get_by_input(self, input_name: str) -> List[CraftingRecipe]:
        return [r for r in self.recipes if input_name in r.inputs]


class ToolInventionEngine:
    """Engine that allows agents to discover new recipes by experimentation."""

    def __init__(self, recipe_db: RecipeDatabase, rng: Optional[random.Random] = None):
        self.recipe_db = recipe_db
        self.rng = rng or random.Random()

    def get_discovery_rate(self) -> float:
        total = len(self.recipe_db.recipes)
        if total == 0:
            return 0.0
        discovered = sum(1 for r in self.recipe_db.recipes if r.discovered)
        return discovered / total

    def try_combine(
        self, item_a: str, item_b: str, inventory: Dict[str, int]
    ) -> Optional[CraftingRecipe]:
        """Try combining two items. May discover a new recipe if one exists."""
        # Find recipes that use both items
        candidates = []
        for recipe in self.recipe_db.recipes:
            if not recipe.discovered:
                inputs = set(recipe.inputs.keys())
                if item_a in inputs and item_b in inputs:
                    candidates.append(recipe)

        if not candidates:
            return None

        # Check if inventory has enough for any candidate
        valid = [
            r
            for r in candidates
            if self.recipe_db.can_craft(r, inventory, allow_undiscovered=True)
        ]
        if not valid:
            return None

        # Chance to discover (30% base rate)
        if self.rng.random() < 0.3:
            recipe = self.rng.choice(valid)
            recipe.discovered = True
            return recipe
        return None

    def suggest_experiment(
        self, inventory: Dict[str, int]
    ) -> Optional[Tuple[str, str]]:
        """Suggest a pair of items from inventory to experiment with."""
        items = list(inventory.keys())
        if len(items) < 2:
            return None
        # Prefer items that appear together in undiscovered recipes
        pairs: List[Tuple[str, str]] = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pairs.append((items[i], items[j]))

        if not pairs:
            return None

        # Score pairs by how many undiscovered recipes they could unlock
        def score(pair):
            a, b = pair
            count = 0
            for recipe in self.recipe_db.recipes:
                if not recipe.discovered:
                    inputs = set(recipe.inputs.keys())
                    if a in inputs and b in inputs:
                        count += 1
            return count

        pairs.sort(key=score, reverse=True)
        return pairs[0]


__all__ = [
    "CraftingRecipe",
    "RecipeDatabase",
    "ToolInventionEngine",
]
