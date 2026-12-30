from __future__ import annotations

import random
from typing import TYPE_CHECKING

from village_sim.cognition import ActionProposal

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState
    from village_sim.simulation.engine import SimulationEngine


class BaselineController:
    """Base class for non-cognitive agent controllers used in benchmarking."""

    def choose_action(
        self,
        agent: AgentState,
        engine: SimulationEngine,
    ) -> ActionProposal:
        raise NotImplementedError


class RandomController(BaselineController):
    """Selects a completely random valid action."""

    ACTIONS = ["move", "eat", "rest", "talk", "gather", "investigate"]
    LOCATIONS = ["field", "forest", "tavern", "well", "home"]

    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng or random.Random(0)

    def choose_action(
        self,
        agent: AgentState,
        engine: SimulationEngine,
    ) -> ActionProposal:
        action = self.rng.choice(self.ACTIONS)
        target = self.rng.choice(self.LOCATIONS)
        return ActionProposal(
            action_type=action,
            reason="random baseline",
            predicted_outcome="unknown",
            target_location=target,
        )


class GreedyController(BaselineController):
    """Always addresses the most urgent need with a simple greedy heuristic."""

    def choose_action(
        self,
        agent: AgentState,
        engine: SimulationEngine,
    ) -> ActionProposal:
        loc = engine.world.location_key_at(agent.position) or agent.home_key

        # Critical survival overrides everything
        if agent.hunger > 0.7:
            if loc in ("field", "tavern") and agent.inventory.get("food", 0) > 0:
                return ActionProposal(
                    action_type="eat",
                    reason="greedy: critical hunger",
                    predicted_outcome="reduce hunger",
                    target_location=loc,
                )
            return ActionProposal(
                action_type="move",
                reason="greedy: move to food",
                predicted_outcome="reach food source",
                target_location="field",
            )

        if agent.fatigue > 0.75 or agent.energy < 0.25:
            if loc in ("house", "tavern"):
                return ActionProposal(
                    action_type="rest",
                    reason="greedy: critical fatigue",
                    predicted_outcome="recover energy",
                    target_location=loc,
                )
            return ActionProposal(
                action_type="move",
                reason="greedy: move to shelter",
                predicted_outcome="reach shelter",
                target_location=agent.home_key,
            )

        if agent.fear > 0.6:
            return ActionProposal(
                action_type="move",
                reason="greedy: flee to safety",
                predicted_outcome="reduce fear",
                target_location=agent.home_key,
            )

        # Default: gather resources
        if loc in ("field", "forest"):
            return ActionProposal(
                action_type="gather",
                reason="greedy: gather resources",
                predicted_outcome="acquire resources",
                target_location=loc,
            )

        # Move to nearest productive location
        target = "field" if agent.hunger > agent.fatigue else "forest"
        return ActionProposal(
            action_type="move",
            reason="greedy: move to resources",
            predicted_outcome="reach gathering spot",
            target_location=target,
        )


class OracleController(BaselineController):
    """Near-optimal baseline that knows the world state perfectly.

    This is an upper-bound baseline. It always knows where resources are
    and never wastes moves.
    """

    def choose_action(
        self,
        agent: AgentState,
        engine: SimulationEngine,
    ) -> ActionProposal:
        loc = engine.world.location_key_at(agent.position) or agent.home_key

        # Perfect survival logic
        if agent.hunger > 0.5:
            if agent.inventory.get("food", 0) > 0 and loc in (
                "field",
                "tavern",
                "house",
            ):
                return ActionProposal(
                    action_type="eat",
                    reason="oracle: consume available food",
                    predicted_outcome="optimal hunger reduction",
                    target_location=loc,
                )
            if loc == "field":
                return ActionProposal(
                    action_type="gather",
                    reason="oracle: gather food at source",
                    predicted_outcome="acquire food directly",
                    target_location="field",
                )
            return ActionProposal(
                action_type="move",
                reason="oracle: perfect path to food",
                predicted_outcome="reach field",
                target_location="field",
            )

        if agent.fatigue > 0.6 or agent.energy < 0.3:
            if loc in ("house", "tavern"):
                return ActionProposal(
                    action_type="rest",
                    reason="oracle: rest in shelter",
                    predicted_outcome="optimal recovery",
                    target_location=loc,
                )
            return ActionProposal(
                action_type="move",
                reason="oracle: perfect path to shelter",
                predicted_outcome="reach home",
                target_location=agent.home_key,
            )

        if agent.health < 0.5:
            if loc == "field" and engine.world.available_resource("field") > 0.1:
                return ActionProposal(
                    action_type="gather",
                    reason="oracle: gather herbs for health",
                    predicted_outcome="improve health",
                    target_location="field",
                )

        # Productive default: gather at the richest nearby source
        best_loc = max(
            [
                ("field", engine.world.available_resource("field")),
                ("forest", engine.world.available_resource("forest")),
            ],
            key=lambda x: x[1],
        )[0]

        if loc == best_loc:
            return ActionProposal(
                action_type="gather",
                reason="oracle: gather at optimal location",
                predicted_outcome="maximize resource gain",
                target_location=best_loc,
            )
        return ActionProposal(
            action_type="move",
            reason="oracle: move to optimal gathering site",
            predicted_outcome="reach best resource node",
            target_location=best_loc,
        )


CONTROLLERS: dict[str, type[BaselineController]] = {
    "random": RandomController,
    "greedy": GreedyController,
    "oracle": OracleController,
}


def get_controller(
    controller_type: str, rng: random.Random | None = None
) -> BaselineController:
    if controller_type == "random":
        return RandomController(rng)
    cls = CONTROLLERS.get(controller_type)
    if cls is None:
        raise ValueError(f"Unknown baseline controller: {controller_type}")
    return cls()
