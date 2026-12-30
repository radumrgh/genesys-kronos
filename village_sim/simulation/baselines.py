"""Simple controllers that serve as experimental controls.

A claim about the cognitive agent means nothing until it is compared with these.
None of them learns, plans or remembers.

The world is generous to those who rest, and that decides their ranking. Resting
works anywhere, but only the field and the tavern feed a villager who carries no
food. ``homebody`` rests where it stands and scores highest on wellbeing.
``random`` comes second: it goes hungrier than the cognitive agent, but rests so
often by chance that it is hardly ever tired. ``greedy`` and ``oracle`` walk to
shelter before resting, pay for the walk and score lowest. Means of ``ablation
controllers`` (5 seeds, 200 ticks, December 2026): homebody 0.93, random 0.86,
cognitive 0.75, oracle 0.70, greedy 0.63. A high score in this world is therefore
not evidence of intelligence.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from village_sim.cognition import ActionProposal
from village_sim.world.models import LocationType

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState
    from village_sim.simulation.engine import SimulationEngine

SHELTERS = (LocationType.HOUSE, LocationType.TAVERN)


def _act(action: str, reason: str, target: str | None) -> ActionProposal:
    return ActionProposal(
        action_type=action,
        reason=reason,
        predicted_outcome=f"baseline {action}",
        target_location=target,
    )


def _has_food(agent: AgentState) -> bool:
    return agent.inventory.get("food", 0) > 0


class BaselineController:
    """Base class for non-cognitive agent controllers used in benchmarking."""

    def choose_action(
        self, agent: AgentState, engine: SimulationEngine
    ) -> ActionProposal:
        raise NotImplementedError


class RandomController(BaselineController):
    """Picks a random action and a random place.

    ``talk`` without a partner makes the agent walk to the well.
    """

    ACTIONS = ["move", "eat", "rest", "talk", "gather", "investigate"]
    PUBLIC_PLACES = ["field", "forest", "tavern", "well"]

    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng or random.Random(0)

    def choose_action(
        self, agent: AgentState, engine: SimulationEngine
    ) -> ActionProposal:
        action = self.rng.choice(self.ACTIONS)
        target = self.rng.choice([*self.PUBLIC_PLACES, agent.home_key])
        return _act(action, "random baseline", target)


class _NeedsController(BaselineController):
    """Shared steps for controllers that walk to a place before using it."""

    name = "needs"

    def _location(self, agent: AgentState, engine: SimulationEngine) -> str | None:
        return engine.world.location_key_at(agent.position)

    def _feed(self, agent: AgentState, engine: SimulationEngine) -> ActionProposal:
        """Eat what is carried; otherwise get food from the field."""
        here = self._location(agent, engine)
        if _has_food(agent):
            return _act("eat", f"{self.name}: hungry, has food", here)
        if here != "field":
            return _act("move", f"{self.name}: hungry, fetch food", "field")
        if engine.world.available_resource("field") >= 0.1:
            return _act("gather", f"{self.name}: hungry, harvest", here)
        return _act("eat", f"{self.name}: hungry, scavenge the bare field", here)

    def _shelter(self, agent: AgentState, engine: SimulationEngine) -> ActionProposal:
        """Rest in a house or tavern; otherwise walk home."""
        here = self._location(agent, engine)
        if here is not None and engine.world.locations[here].kind in SHELTERS:
            return _act("rest", f"{self.name}: rest in shelter", here)
        return _act("move", f"{self.name}: walk to shelter", agent.home_key)

    def _gather_at(
        self, place: str, agent: AgentState, engine: SimulationEngine
    ) -> ActionProposal:
        if self._location(agent, engine) == place:
            return _act("gather", f"{self.name}: gather", place)
        return _act("move", f"{self.name}: go and gather", place)


class GreedyController(_NeedsController):
    """Reacts to a need only once it is urgent, and gathers the rest of the time."""

    name = "greedy"

    def choose_action(
        self, agent: AgentState, engine: SimulationEngine
    ) -> ActionProposal:
        if agent.hunger > 0.7:
            return self._feed(agent, engine)
        if agent.fatigue > 0.75 or agent.energy < 0.25 or agent.fear > 0.6:
            return self._shelter(agent, engine)
        here = self._location(agent, engine)
        if here in ("field", "forest"):
            return self._gather_at(here, agent, engine)
        target = "field" if agent.hunger > agent.fatigue else "forest"
        return self._gather_at(target, agent, engine)


class OracleController(_NeedsController):
    """Acts earlier than ``greedy`` and reads the true resource levels.

    The name is historical. It knows the exact state of the world, but it is a
    hand-written rule and not a proven upper bound on what an agent can achieve.
    """

    name = "oracle"

    def choose_action(
        self, agent: AgentState, engine: SimulationEngine
    ) -> ActionProposal:
        if agent.hunger > 0.5:
            return self._feed(agent, engine)
        if agent.fatigue > 0.6 or agent.energy < 0.3 or agent.health < 0.5:
            return self._shelter(agent, engine)
        richest = max(("field", "forest"), key=engine.world.available_resource)
        return self._gather_at(richest, agent, engine)


class HomebodyController(BaselineController):
    """Eat when hungry, rest when tired, fetch food until stocked, then rest."""

    STOCK = 10

    def choose_action(
        self, agent: AgentState, engine: SimulationEngine
    ) -> ActionProposal:
        here = engine.world.location_key_at(agent.position)
        if agent.hunger > 0.5 and _has_food(agent):
            return _act("eat", "homebody: hungry", here)
        if agent.fatigue > 0.5 or agent.energy < 0.4:
            return _act("rest", "homebody: tired", here)
        if agent.inventory.get("food", 0) >= self.STOCK:
            return _act("rest", "homebody: nothing to do", here)
        if here == "field":
            return _act("gather", "homebody: stock up", here)
        return _act("move", "homebody: fetch food", "field")


CONTROLLERS: dict[str, type[BaselineController]] = {
    "random": RandomController,
    "greedy": GreedyController,
    "oracle": OracleController,
    "homebody": HomebodyController,
}


def validate_controller(controller_type: str) -> None:
    """Raise ``ValueError`` unless the engine can really run this controller."""
    if controller_type == "cognitive" or controller_type in CONTROLLERS:
        return
    available = ", ".join(["cognitive", *CONTROLLERS])
    raise ValueError(
        f"Unknown controller {controller_type!r}. Available controllers: {available}"
    )


def get_controller(
    controller_type: str, rng: random.Random | None = None
) -> BaselineController:
    validate_controller(controller_type)
    if controller_type == "random":
        return RandomController(rng)
    if controller_type not in CONTROLLERS:
        raise ValueError(f"{controller_type!r} is not a baseline controller")
    return CONTROLLERS[controller_type]()
