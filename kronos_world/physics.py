"""What a treatment does to a root, how good the pot is, and the best recipe there is.

Everything here is hidden from the people. The order of random draws is part of the
specification: it makes a valley equal to the one of the frozen prototype.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TREATMENTS = 6
STRENGTHS = 2
MAX_STEPS = 5
CONDITIONS = 4  # hidden numbers of a batch of root; the first two show, roughly
CODES = TREATMENTS * STRENGTHS  # a step of a recipe is treatment * STRENGTHS + strength
DOSES = np.array([0.6, 1.3], np.float32)
NOTHING = -1  # an unused step of a recipe


@dataclass(frozen=True)
class Config:
    """The constants of section 4 of the design. Ticks are the unit of time."""

    people: int = 50
    open_pits: int = 6

    departure: float = 1.2  # how far this valley's treatments differ from the common ones
    raw_distance: float = 1.8  # how far a fresh root is from food
    pit_spread: float = 0.5
    forgiveness: float = 1.8  # how far from perfect a root may end and still feed
    regime_sharpness: float = 4.0
    batch_noise: float = 0.12
    luck: float = 0.2
    least_food: float = 0.03
    look_noise: float = 0.25

    pit_stock: float = 4500.0  # pots in a new pit, times 0.5 to 1.5
    flood_chance: float = 1 / 8000

    gather_ticks: int = 5
    write_ticks: int = 6
    misread_strength: float = 0.25
    misjudged_food: float = 0.25
    tablet_places: int = 40
    tablet_wear: float = 1 / 250  # chance per mark and tick

    living_cost: float = 0.01
    energy_at_birth: float = 1.0  # also what a child costs its parent
    energy_cap: float = 3.0
    energy_for_child: float = 2.0
    shortest_life: int = 1000
    longest_life: int = 1400
    migrant_chance: float = 0.004

    def __post_init__(self) -> None:
        for name, least in (("people", 1), ("open_pits", 1), ("tablet_places", 0)):
            if getattr(self, name) < least:
                raise ValueError(f"{name} must be at least {least}")


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def _simplex(dimensions: int) -> np.ndarray:
    """Directions that together can push anywhere; without them most roots are beyond help."""
    corners = np.eye(dimensions + 1) - 1 / (dimensions + 1)
    return _unit(corners @ np.linalg.svd(corners)[2][:dimensions].T)


# What treatments do in general, the same in every valley, so instinct may know it.
_common = np.random.default_rng(424242)
_turn = np.linalg.qr(_common.normal(size=(CONDITIONS, CONDITIONS)))[0]
_extra = _unit(_common.normal(size=(TREATMENTS - CONDITIONS - 1, CONDITIONS)))
COMMON_PUSH = np.concatenate([_simplex(CONDITIONS) @ _turn, _extra]) * 1.2
COMMON_SENSE = _unit(_common.normal(size=(TREATMENTS, CONDITIONS)))
COMMON_THRESHOLD = _common.normal(size=TREATMENTS) * 0.35
COMMON_OTHER_PUSH = _unit(_common.normal(size=(TREATMENTS, CONDITIONS))) * 0.9
RAW_DIRECTION = np.array([1.3, -1.1, 0.9, -0.8])


class Physics:
    """The principles of one valley: 78 numbers that never change.

    ``sense`` and ``threshold`` decide which of two regimes a treatment finds a root
    in; ``push`` and ``other_push`` say what it then does.
    """

    def __init__(self, seed: int, config: Config) -> None:
        self.seed = seed
        self.config = config
        random = np.random.default_rng([seed, 1])
        shape = (TREATMENTS, CONDITIONS)
        spread = config.departure
        self.push = (COMMON_PUSH + spread * 0.7 * random.normal(size=shape)).astype("f4")
        self.other_push = (
            COMMON_OTHER_PUSH + spread * 0.7 * random.normal(size=shape)
        ).astype("f4")
        self.sense = _unit(COMMON_SENSE + spread * 0.7 * random.normal(size=shape)).astype("f4")
        self.threshold = (
            COMMON_THRESHOLD + spread * 0.5 * random.normal(size=TREATMENTS)
        ).astype("f4")

    def pit(self, number: int) -> tuple[np.ndarray, np.ndarray]:
        """Hidden condition and visible look of the ``number``-th pit of this valley."""
        random = np.random.default_rng([self.seed, 2, number])
        condition = (
            random.normal(size=CONDITIONS) * self.config.pit_spread
            + self.config.raw_distance * RAW_DIRECTION
        )
        look = condition[:2] + self.config.look_noise * random.normal(size=2)
        return condition.astype("f4"), look.astype("f4")

    def treat(self, condition: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Conditions (..., 4) after one step each; ``NOTHING`` leaves a root as it is."""
        used = np.maximum(codes, 0)
        treatment = used // STRENGTHS
        lean = (self.sense[treatment] * condition).sum(-1) - self.threshold[treatment]
        regime = 1 / (1 + np.exp(np.clip(-self.config.regime_sharpness * lean, -40, 40)))
        regime = regime[..., None].astype("f4")
        dose = np.where(codes >= 0, DOSES[used % STRENGTHS], 0)[..., None].astype("f4")
        return condition + dose * (
            regime * self.push[treatment] + (1 - regime) * self.other_push[treatment]
        )

    def food(self, condition: np.ndarray) -> np.ndarray:
        """Food in a pot, before luck."""
        distance = (condition * condition).sum(-1)
        return self.config.least_food + (1 + distance / self.config.forgiveness**2) ** -2.0

    def cook(self, condition: np.ndarray, recipes: np.ndarray) -> np.ndarray:
        """Food from roots (..., 4) treated by recipes (..., 5)."""
        for step in range(MAX_STEPS):
            condition = self.treat(condition, recipes[..., step])
        return self.food(condition)


def _spell(number: int, length: int) -> list[int]:
    """The ``number``-th recipe of ``length`` steps, in the order the search visits them."""
    recipe = [NOTHING] * MAX_STEPS
    for place in range(length - 1, -1, -1):
        recipe[place] = number % CODES
        number //= CODES
    return recipe


def rank_recipes(
    physics: Physics, condition: np.ndarray, top: int = 60, draws: int = 48
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recipes for a root, their mean food and their food per tick; unsorted.

    All 271,453 recipes are tried on the mean root. The ``top`` of each length are
    then judged again under the real variation between batches.
    """
    config = physics.config
    ticks = config.gather_ticks + 1
    level = condition[None]
    rates = [np.array([physics.food(condition) / ticks])]
    for length in range(1, MAX_STEPS):
        level = physics.treat(
            np.repeat(level, CODES, 0), np.tile(np.arange(CODES), len(level))
        )
        rates.append(physics.food(level) / (ticks + length))
    last = np.empty((len(level), CODES), "f4")
    for code in range(CODES):
        last[:, code] = physics.food(physics.treat(level, np.full(len(level), code)))
    rates.append(last.ravel() / (ticks + MAX_STEPS))

    recipes = np.array(
        [
            _spell(int(number), length)
            for length, rate in enumerate(rates)
            for number in np.argpartition(-rate, min(top, len(rate) - 1))[:top]
        ]
    )
    noise = np.random.default_rng(0).normal(size=(draws, 1, CONDITIONS)).astype("f4")
    roots = condition + config.batch_noise * noise
    food = physics.cook(
        np.broadcast_to(roots, (draws, len(recipes), CONDITIONS)),
        np.broadcast_to(recipes, (draws, *recipes.shape)),
    ).mean(0)
    return recipes, food, food / (ticks + (recipes >= 0).sum(1))


def best_recipe(physics: Physics, condition: np.ndarray) -> tuple[np.ndarray, float]:
    """The recipe with the most food per tick for a root, and that rate."""
    recipes, _, rates = rank_recipes(physics, condition)
    best = rates.argmax()
    return recipes[best], float(rates[best])
