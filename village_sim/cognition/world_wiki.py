from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class WikiEntry:
    """A single entry in the World Wiki."""

    topic: str
    category: str  # biomes, blocks, recipes, survival, mobs, weather
    text: str
    tags: List[str] = field(default_factory=list)


class WorldWiki:
    """In-game encyclopedia with curated, structured knowledge.

    Unlike the general KnowledgeBase (Phase 7) which uses bag-of-words
    on arbitrary text, WorldWiki is organized by categories and topics
    relevant to the voxel world.
    """

    def __init__(self, seed: int = 42):
        self._entries: List[WikiEntry] = []
        self._by_category: Dict[str, List[WikiEntry]] = {}
        self._by_topic: Dict[str, WikiEntry] = {}
        self._rng = random.Random(seed)
        self._seed_entries()

    def _seed_entries(self) -> None:
        """Populate with curated survival knowledge."""
        entries = [
            # Biomes
            WikiEntry(
                topic="plains",
                category="biomes",
                text="Plains have grass, dirt, and occasional trees. Good for building and farming.",
                tags=["grass", "dirt", "trees", "farming"],
            ),
            WikiEntry(
                topic="forest",
                category="biomes",
                text="Forests are dense with wood and leaves. Good source of wood but visibility is low.",
                tags=["wood", "leaves", "trees"],
            ),
            WikiEntry(
                topic="desert",
                category="biomes",
                text="Deserts have sand and cactus. No wood grows here. Water is scarce.",
                tags=["sand", "cactus", "scarce"],
            ),
            WikiEntry(
                topic="mountain",
                category="biomes",
                text="Mountains have exposed stone and ore. Dangerous falls but rich in minerals.",
                tags=["stone", "ore", "dangerous"],
            ),
            # Blocks
            WikiEntry(
                topic="wood",
                category="blocks",
                text="Wood comes from trees. It is harvestable by hand but faster with an axe. Used for crafting sticks, tools, and building.",
                tags=["tree", "axe", "crafting"],
            ),
            WikiEntry(
                topic="stone",
                category="blocks",
                text="Stone is common underground. Requires a pickaxe to harvest. Used for furnaces, tools, and building.",
                tags=["pickaxe", "underground", "building"],
            ),
            WikiEntry(
                topic="iron_ore",
                category="blocks",
                text="Iron ore is found in mountains and deep underground. Mine with a stone pickaxe or better. Smelt in furnace to get iron ingots.",
                tags=["pickaxe", "furnace", "smelt", "mountain"],
            ),
            WikiEntry(
                topic="coal",
                category="blocks",
                text="Coal ore provides coal when mined. Used for torches and furnace fuel.",
                tags=["torch", "furnace", "fuel"],
            ),
            WikiEntry(
                topic="dirt",
                category="blocks",
                text="Dirt is everywhere. Can be harvested by hand or with a shovel. Grass grows on top.",
                tags=["shovel", "grass", "common"],
            ),
            # Recipes / Crafting
            WikiEntry(
                topic="pickaxe",
                category="recipes",
                text="Pickaxes are crafted with sticks and material (wood, stone, iron, gold, diamond). Used to mine stone and ore.",
                tags=["stick", "wood", "stone", "iron", "mine"],
            ),
            WikiEntry(
                topic="axe",
                category="recipes",
                text="Axes are crafted with sticks and material. Used to chop wood faster.",
                tags=["stick", "wood", "chop"],
            ),
            WikiEntry(
                topic="furnace",
                category="recipes",
                text="A furnace is crafted from 8 stone blocks. Used to smelt ore and cook food.",
                tags=["stone", "smelt", "cook", "ore"],
            ),
            WikiEntry(
                topic="torch",
                category="recipes",
                text="Torches are crafted from coal and a stick. Provides light.",
                tags=["coal", "stick", "light"],
            ),
            # Survival
            WikiEntry(
                topic="first_night",
                category="survival",
                text="On your first night: find wood, craft a crafting table, make wooden tools, build a small shelter before dark.",
                tags=["wood", "crafting", "shelter", "night"],
            ),
            WikiEntry(
                topic="tool_progression",
                category="survival",
                text="Progression: wood pickaxe -> mine stone -> stone pickaxe -> mine iron -> iron pickaxe -> mine diamond.",
                tags=["wood", "stone", "iron", "diamond", "pickaxe"],
            ),
            WikiEntry(
                topic="food_sources",
                category="survival",
                text="Food sources: wheat from farms, meat from hunting, apples from trees. Build a farm for renewable food.",
                tags=["wheat", "farm", "meat", "apple"],
            ),
            WikiEntry(
                topic="shelter",
                category="survival",
                text="A good shelter has walls, a roof, and a door. Being inside reduces fatigue faster.",
                tags=["house", "fatigue", "door", "walls"],
            ),
            # Weather
            WikiEntry(
                topic="rain",
                category="weather",
                text="Rain wets the ground but helps crops grow. Visibility is reduced.",
                tags=["crops", "visibility"],
            ),
            WikiEntry(
                topic="night",
                category="weather",
                text="Night is dangerous. Visibility is low. Stay in shelter or carry torches.",
                tags=["danger", "torch", "shelter"],
            ),
        ]
        for e in entries:
            self.add(e)

    def add(self, entry: WikiEntry) -> None:
        self._entries.append(entry)
        self._by_category.setdefault(entry.category, []).append(entry)
        self._by_topic[entry.topic] = entry

    def query(
        self, query_text: str, category: Optional[str] = None, top_k: int = 3
    ) -> List[WikiEntry]:
        """Search entries by keyword overlap."""
        query_words = set(_tokenize(query_text))
        candidates = self._entries
        if category:
            candidates = self._by_category.get(category, [])

        scored = []
        for entry in candidates:
            entry_words = set(_tokenize(entry.text))
            tag_words = set(t.lower() for t in entry.tags)
            all_words = entry_words | tag_words
            score = _jaccard(query_words, all_words)
            scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for score, entry in scored[:top_k] if score > 0]

    def get(self, topic: str) -> Optional[WikiEntry]:
        return self._by_topic.get(topic)

    def random_tip(self, category: Optional[str] = None) -> Optional[WikiEntry]:
        """Return a random entry, optionally from a category."""
        candidates = self._entries
        if category:
            candidates = self._by_category.get(category, [])
        if not candidates:
            return None
        return self._rng.choice(candidates)

    def categories(self) -> List[str]:
        return list(self._by_category.keys())

    def topics_in(self, category: str) -> List[str]:
        return [e.topic for e in self._by_category.get(category, [])]

    def state_dict(self) -> dict:
        return {
            "entries": [
                {
                    "topic": e.topic,
                    "category": e.category,
                    "text": e.text,
                    "tags": e.tags,
                }
                for e in self._entries
            ]
        }

    def load_state_dict(self, state: dict) -> None:
        self._entries.clear()
        self._by_category.clear()
        self._by_topic.clear()
        for e in state.get("entries", []):
            self.add(
                WikiEntry(
                    topic=e["topic"],
                    category=e["category"],
                    text=e["text"],
                    tags=e.get("tags", []),
                )
            )


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z_]+", text.lower())


def _jaccard(a: set, b: set) -> float:
    if not a:
        return 0.0
    intersection = a & b
    union = a | b
    if not union:
        return 0.0
    return len(intersection) / len(union)


__all__ = ["WorldWiki", "WikiEntry"]
