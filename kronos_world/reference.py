"""The ends of the scale, and villagers who are told the principles. None is a rival.

Ported from the frozen prototype with every random draw in its old place.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from kronos_world.minds import Arm, Mind, Plan, by_name, cook
from kronos_world.physics import (
    CODES,
    CONDITIONS,
    MAX_STEPS,
    RAW_DIRECTION,
    Config,
    Physics,
    best_recipe,
    rank_recipes,
)
from kronos_world.recipes import count_steps, recipe_number, tidy
from kronos_world.valley import ATE, News


class RandomCook(Mind):
    """Any pit, any recipe. The 0 of the scale."""

    def decide(self, person: int) -> Plan:
        place = self.random.integers(self.seen.open_pits)
        length = self.random.integers(0, MAX_STEPS + 1)
        return cook(place, tidy(self.random.integers(0, CODES, length)))


@lru_cache(maxsize=4096)
def best_at_pit(seed: int, config: Config, number: int) -> tuple[np.ndarray, float]:
    """The best recipe at the n-th pit of a valley and its food per tick of work."""
    physics = Physics(seed, config)
    recipe, rate = best_recipe(physics, physics.pit(number)[0])
    recipe.flags.writeable = False  # shared by everybody who asks
    return recipe, rate


class Oracle(Mind):
    """Cooks the best recipe at the best open pit. The 1 of the scale, not a ceiling."""

    breaks_physics = "knows the hidden condition of every pit and all principles"
    needs_valley = True

    def decide(self, person: int) -> Plan:
        valley = self.valley
        known = [
            best_at_pit(valley.seed, valley.config, int(number)) for number in valley.pit_number
        ]
        place = int(np.argmax([rate for _, rate in known]))
        return cook(place, known[place][0])


class _Tried:
    """How one recipe did at one pit."""

    __slots__ = ("pots", "log_food", "recipe", "food")

    def __init__(self, recipe: np.ndarray) -> None:
        self.pots = 0
        self.log_food = 0.0
        self.recipe = recipe
        self.food = 0.0


class ToldPrinciples(Mind):
    """Villagers who are told how treatments work here, but not what is in a pit.

    They hold a cloud of guesses about each pit. With ``learns_pits`` the cloud is
    corrected by every pot that anybody eats; without it, it only fits the look.
    """

    breaks_physics = "is told the principles; what is learned about pits is shared for free"
    needs_valley = True
    physics: Physics | None = None  # a fitted guess of the principles can be given instead
    learns_pits = True
    explore = 0.12
    guesses = 800
    update_every = 40  # ticks

    def setup(self) -> None:
        if self.physics is None:
            self.physics = self.valley.physics
        self.usual = self.valley.config.raw_distance * RAW_DIRECTION
        self.look: dict[int, np.ndarray] = {}
        self.cloud: dict[int, np.ndarray] = {}
        self.candidates: dict[int, np.ndarray] = {}  # what the principles recommend
        self.plan_at: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # after tasting
        self.new_pots: dict[int, list[tuple[np.ndarray, float]]] = {}
        self.pots_at: dict[int, int] = {}
        self.tried: dict[int, dict[int, _Tried]] = {}

    def _from_look(self, pit: int, count: int) -> np.ndarray:
        """Guesses that fit only the look of the pit."""
        config = self.valley.config
        precision = 1 / config.pit_spread**2, 1 / config.look_noise**2
        variance = 1 / (precision[0] + precision[1])
        guess = self.random.normal(size=(count, CONDITIONS)) * config.pit_spread + self.usual
        centre = self.usual[:2] / config.pit_spread**2 + self.look[pit] / config.look_noise**2
        guess[:, :2] = centre * variance + np.sqrt(variance) * self.random.normal(
            size=(count, 2)
        )
        return guess.astype("f4")

    def _cloud(self, pit: int) -> np.ndarray:
        if pit not in self.cloud:
            self.look[pit] = self.seen.pit_look[self.seen.open_place(pit)].copy()
            self.cloud[pit] = self._from_look(pit, self.guesses)
        return self.cloud[pit]

    def _recommend(self, pit: int) -> np.ndarray:
        cloud = self._cloud(pit)
        if self.pots_at.get(pit, 0):
            root = cloud[self.random.integers(self.guesses)]
        else:
            root = cloud.mean(0)
        recipes, _, rates = rank_recipes(self.physics, root, top=40, draws=16)
        return recipes[np.argsort(-rates)][:12]

    def _plan(self, pit: int) -> tuple[np.ndarray, np.ndarray]:
        """Recipes for a pit and their food, best first: the promise, corrected by tasting."""
        if pit not in self.candidates:
            self.candidates[pit] = self._recommend(pit)
            self.plan_at.pop(pit, None)
        if pit not in self.plan_at:
            ticks = self.seen.gather_ticks + 1
            tried = self.tried.get(pit, {})
            best = sorted(
                tried.values(),
                key=lambda t: -(t.food + 0.03) / (t.pots + 1) / (ticks + count_steps(t.recipe)),
            )[:8]
            pool = [*self.candidates[pit], *(t.recipe for t in best)]
            by_number = {recipe_number(recipe): recipe for recipe in pool}
            recipes = np.array(list(by_number.values()))
            roots = self._cloud(pit)[self.random.integers(0, self.guesses, 64)]
            promise = self.physics.cook(
                np.repeat(roots[:, None], len(recipes), 1), np.repeat(recipes[None], 64, 0)
            ).mean(0)
            pots = np.array([tried[n].pots if n in tried else 0 for n in by_number])
            eaten = np.array([tried[n].food if n in tried else 0.0 for n in by_number])
            food = (2 * promise + eaten) / (2 + pots)
            order = np.argsort(-food / (ticks + (recipes >= 0).sum(1)))
            self.plan_at[pit] = recipes[order], food[order]
        return self.plan_at[pit]

    def decide(self, person: int) -> Plan:
        plans = [self._plan(int(pit)) for pit in self.seen.pit_number]
        ticks = self.seen.gather_ticks + 1
        place = int(np.argmax([f[0] / (ticks + count_steps(r[0])) for r, f in plans]))
        choice = 0
        if self.learns_pits and self.random.random() < self.explore:
            if self.random.random() >= 0.6:
                place = int(self.random.integers(self.seen.open_pits))
            choice = int(self.random.integers(len(plans[place][0])))
        return cook(place, plans[place][0][choice])

    def learn(self, news: News) -> None:
        if self.learns_pits and news.how == ATE and news.pit in self.cloud:
            self.new_pots.setdefault(news.pit, []).append((news.recipe, news.food))

    def after(self, news, born, died) -> None:
        super().after(news, born, died)
        if self.seen.tick % self.update_every:
            return
        for pit, pots in self.new_pots.items():
            if pots:
                self._note(pit, pots)
                before = self.cloud[pit].mean(0)
                self._sharpen(pit)
                self.plan_at.pop(pit, None)
                moved = np.abs(self.cloud[pit].mean(0) - before).max()
                if moved > 0.04 or self.seen.tick % 400 == 0:
                    self.candidates.pop(pit, None)

    def _note(self, pit: int, pots: list[tuple[np.ndarray, float]]) -> None:
        tried = self.tried.setdefault(pit, {})
        for recipe, food in pots:
            entry = tried.setdefault(recipe_number(recipe), _Tried(recipe))
            entry.pots += 1
            entry.log_food += np.log(food) + self.valley.config.luck**2 / 2
            entry.food += food
        self.pots_at[pit] = self.pots_at.get(pit, 0) + len(pots)
        pots.clear()

    def _sharpen(self, pit: int) -> None:
        """Move the cloud towards what explains the 60 recipes tried most.

        Three rounds: old guesses jittered at several scales plus a fifth of fresh ones,
        all scored on everything known and drawn again by that score.
        """
        config, random, count = self.valley.config, self.random, self.guesses
        most = sorted(self.tried[pit].values(), key=lambda t: -t.pots)[:60]
        recipes = np.array([t.recipe for t in most])
        pots = np.array([t.pots for t in most], float)
        log_food = np.array([t.log_food for t in most]) / pots
        for slack in (0.4, 0.2, 0.1):
            scale = random.choice([0.0, 0.02, 0.08, 0.3], (count, 1))
            guess = self.cloud[pit] + scale * random.normal(size=(count, CONDITIONS))
            fresh = count // 5
            guess[:fresh] = self._from_look(pit, fresh)
            guess = guess.astype("f4")
            food = 0
            for _ in range(3):
                noise = random.normal(size=guess.shape).astype("f4")
                roots = np.repeat((guess + config.batch_noise * noise)[:, None], len(recipes), 1)
                food = food + self.physics.cook(roots, np.repeat(recipes[None], count, 0))
            miss = np.log(food / 3) - log_food
            score = (
                -(miss * miss / 2 / (config.luck**2 / pots + slack**2)).sum(1)
                - (((guess - self.usual) / config.pit_spread) ** 2).sum(1) / 2
                - (((guess[:, :2] - self.look[pit]) / config.look_noise) ** 2).sum(1) / 2
            )
            chance = np.exp(score - score.max())
            chance /= chance.sum()
            self.cloud[pit] = guess[random.choice(count, count, p=chance)]


REFERENCES = by_name(
    Arm("random", RandomCook, note="any pit, any recipe: 0 on the scale"),
    Arm("oracle", Oracle, note="knows everything: 1 on the scale"),
    Arm(
        "told_prior",
        ToldPrinciples,
        {"learns_pits": False},
        note="told the principles, remembers no pit",
    ),
    Arm("told_pooled", ToldPrinciples, note="told the principles; practical ceiling", heavy=True),
)
