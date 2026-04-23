from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ToolStats:
    """Statistics for a crafted tool."""

    durability: int
    max_durability: int
    harvest_speed_multiplier: float = 1.0
    damage_bonus: float = 0.0
    defense_bonus: float = 0.0


TOOL_PROPERTIES = {
    # Pickaxes
    "wood_pickaxe": {
        "durability": 60,
        "harvest_speed_multiplier": 2.0,
        "effective": ["stone", "ore"],
    },
    "stone_pickaxe": {
        "durability": 132,
        "harvest_speed_multiplier": 3.0,
        "effective": ["stone", "ore"],
    },
    "iron_pickaxe": {
        "durability": 251,
        "harvest_speed_multiplier": 4.0,
        "effective": ["stone", "ore"],
    },
    "gold_pickaxe": {
        "durability": 33,
        "harvest_speed_multiplier": 5.0,
        "effective": ["stone", "ore"],
    },
    "diamond_pickaxe": {
        "durability": 1562,
        "harvest_speed_multiplier": 6.0,
        "effective": ["stone", "ore", "obsidian"],
    },
    # Axes
    "wood_axe": {
        "durability": 60,
        "harvest_speed_multiplier": 2.0,
        "effective": ["wood", "leaves"],
    },
    "stone_axe": {
        "durability": 132,
        "harvest_speed_multiplier": 3.0,
        "effective": ["wood", "leaves"],
    },
    "iron_axe": {
        "durability": 251,
        "harvest_speed_multiplier": 4.0,
        "effective": ["wood", "leaves"],
    },
    "gold_axe": {
        "durability": 33,
        "harvest_speed_multiplier": 5.0,
        "effective": ["wood", "leaves"],
    },
    "diamond_axe": {
        "durability": 1562,
        "harvest_speed_multiplier": 6.0,
        "effective": ["wood", "leaves"],
    },
    # Shovels
    "wood_shovel": {
        "durability": 60,
        "harvest_speed_multiplier": 2.0,
        "effective": ["dirt", "sand", "gravel"],
    },
    "stone_shovel": {
        "durability": 132,
        "harvest_speed_multiplier": 3.0,
        "effective": ["dirt", "sand", "gravel"],
    },
    "iron_shovel": {
        "durability": 251,
        "harvest_speed_multiplier": 4.0,
        "effective": ["dirt", "sand", "gravel"],
    },
    # Swords
    "wood_sword": {"durability": 60, "damage_bonus": 4.0},
    "stone_sword": {"durability": 132, "damage_bonus": 5.0},
    "iron_sword": {"durability": 251, "damage_bonus": 6.0},
    "diamond_sword": {"durability": 1562, "damage_bonus": 7.0},
    # Armor
    "leather_helmet": {"durability": 56, "defense_bonus": 1.0},
    "leather_chestplate": {"durability": 81, "defense_bonus": 3.0},
    "leather_leggings": {"durability": 76, "defense_bonus": 2.0},
    "leather_boots": {"durability": 66, "defense_bonus": 1.0},
    "iron_helmet": {"durability": 166, "defense_bonus": 2.0},
    "iron_chestplate": {"durability": 242, "defense_bonus": 6.0},
    "iron_leggings": {"durability": 226, "defense_bonus": 5.0},
    "iron_boots": {"durability": 196, "defense_bonus": 2.0},
    "diamond_helmet": {"durability": 364, "defense_bonus": 3.0},
    "diamond_chestplate": {"durability": 529, "defense_bonus": 8.0},
    "diamond_leggings": {"durability": 496, "defense_bonus": 6.0},
    "diamond_boots": {"durability": 430, "defense_bonus": 3.0},
}


class ToolAffordanceEngine:
    """Engine that tracks equipped tools and their effects on agent capabilities."""

    def __init__(self):
        self._tools: Dict[str, ToolStats] = {}

    def equip_tool(self, agent_id: str, tool_name: str) -> bool:
        """Equip a tool for an agent. Returns False if tool doesn't exist."""
        props = TOOL_PROPERTIES.get(tool_name)
        if props is None:
            return False
        self._tools[agent_id] = ToolStats(
            durability=props["durability"],
            max_durability=props["durability"],
            harvest_speed_multiplier=props.get("harvest_speed_multiplier", 1.0),
            damage_bonus=props.get("damage_bonus", 0.0),
            defense_bonus=props.get("defense_bonus", 0.0),
        )
        return True

    def unequip_tool(self, agent_id: str) -> None:
        self._tools.pop(agent_id, None)

    def get_tool(self, agent_id: str) -> Optional[ToolStats]:
        return self._tools.get(agent_id)

    def use_tool(self, agent_id: str) -> bool:
        """Consume 1 durability. Returns True if tool broke."""
        tool = self._tools.get(agent_id)
        if tool is None:
            return False
        tool.durability -= 1
        if tool.durability <= 0:
            self.unequip_tool(agent_id)
            return True  # tool broke
        return False

    def harvest_speed(self, agent_id: str, block_type: str) -> float:
        """Return harvest speed multiplier for the agent's equipped tool."""
        tool = self._tools.get(agent_id)
        if tool is None:
            return 1.0
        props = None
        for name, p in TOOL_PROPERTIES.items():
            if name == self._find_tool_name(agent_id):
                props = p
                break
        if props and "effective" in props and block_type in props["effective"]:
            return tool.harvest_speed_multiplier
        return 1.0

    def _find_tool_name(self, agent_id: str) -> Optional[str]:
        # Reverse lookup - not efficient but simple
        for name in TOOL_PROPERTIES:
            if self._tools.get(agent_id) is not None:
                # We can't reverse-lookup easily; store name in ToolStats
                pass
        return None

    def total_defense(self, agent_id: str) -> float:
        """Return total defense bonus from all equipped armor."""
        # For simplicity, armor is stored separately
        return 0.0


class AgentEquipment:
    """Per-agent equipment manager: main hand + armor slots."""

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.main_hand: Optional[str] = None  # tool name
        self.armor: Dict[str, Optional[str]] = {
            "helmet": None,
            "chestplate": None,
            "leggings": None,
            "boots": None,
        }
        self._durability: Dict[str, int] = {}

    def equip(self, slot: str, item: str) -> bool:
        """Equip item into slot. Returns False if item is not valid equipment."""
        if slot == "main_hand":
            if item in TOOL_PROPERTIES:
                self.main_hand = item
                self._durability[item] = TOOL_PROPERTIES[item]["durability"]
                return True
            return False
        if slot in self.armor:
            if item in TOOL_PROPERTIES and slot in item:
                self.armor[slot] = item
                self._durability[item] = TOOL_PROPERTIES[item]["durability"]
                return True
            return False
        return False

    def unequip(self, slot: str) -> Optional[str]:
        if slot == "main_hand":
            old = self.main_hand
            self.main_hand = None
            return old
        if slot in self.armor:
            old = self.armor[slot]
            self.armor[slot] = None
            return old
        return None

    def use_main_hand(self) -> Optional[str]:
        """Consume 1 durability from main hand. Returns item name if broke."""
        if self.main_hand is None:
            return None
        self._durability[self.main_hand] -= 1
        if self._durability[self.main_hand] <= 0:
            broken = self.main_hand
            self.main_hand = None
            return broken
        return None

    def harvest_multiplier(self, block_category: str) -> float:
        """Return speed multiplier for harvesting a block category."""
        if self.main_hand is None:
            return 1.0
        props = TOOL_PROPERTIES.get(self.main_hand, {})
        effective = props.get("effective", [])
        if block_category in effective:
            return props.get("harvest_speed_multiplier", 1.0)
        return 1.0

    def total_defense(self) -> float:
        total = 0.0
        for item in self.armor.values():
            if item:
                total += TOOL_PROPERTIES.get(item, {}).get("defense_bonus", 0.0)
        return total

    def state_dict(self) -> dict:
        return {
            "main_hand": self.main_hand,
            "armor": dict(self.armor),
            "durability": dict(self._durability),
        }

    def load_state_dict(self, state: dict) -> None:
        self.main_hand = state.get("main_hand")
        self.armor = dict(state.get("armor", {}))
        self._durability = dict(state.get("durability", {}))


class EquipmentManager:
    """Central registry for all agent equipment."""

    def __init__(self):
        self._equipments: Dict[str, AgentEquipment] = {}

    def get_or_create(self, agent_id: str) -> AgentEquipment:
        if agent_id not in self._equipments:
            self._equipments[agent_id] = AgentEquipment(agent_id)
        return self._equipments[agent_id]

    def remove(self, agent_id: str) -> None:
        self._equipments.pop(agent_id, None)


__all__ = [
    "ToolStats",
    "TOOL_PROPERTIES",
    "ToolAffordanceEngine",
    "AgentEquipment",
    "EquipmentManager",
]
