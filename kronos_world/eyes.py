"""What one person can see. Everything else in the valley raises ``HiddenError``."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

# Section 5 of the design: always visible, to everybody.
VISIBLE = (
    "alive",  # per person
    "busy",  # per person: ticks until free
    "age",  # per person
    "energy",  # per person: how well fed
    "last_pit",  # per person: where the pot at the door came from; -1 = no pot
    "pit_number",  # per open pit: the how-manieth pit of this valley it is
    "pit_look",  # per open pit: two numbers, a rough view of two of the four hidden ones
    "tablet_stands",  # per tablet place
)
# Known to everyone from the start: how long things take and what a body needs.
KNOWN_RULES = (
    "people",
    "open_pits",
    "gather_ticks",
    "write_ticks",
    "tablet_places",
    "living_cost",
    "energy_at_birth",
    "energy_cap",
    "energy_for_child",
    "shortest_life",
    "longest_life",
)


class HiddenError(AttributeError):
    """A mind asked for something a person cannot see."""


class Eyes:
    """The view of one person, ``me``, or of nobody in particular (``me`` is None).

    It hands out copies of the visible arrays, so what a mind keeps stays as it was seen
    and cannot change the world, and it holds no way back to the valley.
    """

    __slots__ = ("me", "_seen")

    def __init__(self, seen: Mapping[str, object], me: int | None = None) -> None:
        self._seen = seen
        self.me = me

    def __getattr__(self, name: str):
        if not name.startswith("_") and name in self._seen:
            value = self._seen[name]
            return value.copy() if isinstance(value, np.ndarray) else value
        raise HiddenError(f"hidden from people: {name}")

    @property
    def tick(self) -> int:
        return int(self._seen["clock"][0])

    @property
    def my_energy(self) -> float:
        return float(self._seen["energy"][self.me])

    @property
    def my_age(self) -> int:
        return int(self._seen["age"][self.me])

    def open_place(self, pit_number: int) -> int | None:
        """Where a pit is among the open ones, or None if it has closed."""
        places = np.flatnonzero(self._seen["pit_number"] == pit_number)
        return int(places[0]) if len(places) else None

    def neighbours_with_a_pot(self) -> np.ndarray:
        """Everybody else alive whose last pot can be watched."""
        if self.me is None:
            raise HiddenError("nobody in particular has no neighbours")
        there = self._seen["alive"] & (self._seen["last_pit"] >= 0)
        there[self.me] = False
        return np.flatnonzero(there)


def visible_part(valley) -> Mapping[str, object]:
    """The visible arrays of a valley, read-only. They follow the valley as it changes."""
    seen: dict[str, object] = {"clock": _read_only(valley.clock)}
    seen.update((name, _read_only(getattr(valley, name))) for name in VISIBLE)
    seen.update((name, getattr(valley.config, name)) for name in KNOWN_RULES)
    return MappingProxyType(seen)


def _read_only(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view
