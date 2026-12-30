"""python -m kronos_lab.experiments.shared_fate.review tune|fresh|worlds

Independent review: a stronger copying control, repaired versions of the full arm,
and worlds the author did not try. Nothing here touches the frozen claims or result.
Settings are tuned on seeds below 1000 over the same 300 generations that count.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from . import HAND_WRITTEN, MEMORY, SHARED_RULE
from .controls import HandWritten
from .mechanism import Policy, Village
from .tuning import GRIDS, TUNE_SEEDS, grid
from .world import FORGET, REGIMES, World, make_world

CHOICES = Path(__file__).with_name("review.json")
FRESH_SEEDS = range(5000, 5020)


@dataclass(frozen=True)
class Shelving:
    protect: int = 33  # the dearest known tables that must have two safe copies
    apart: float = 0.5  # two copies are safe when their shared fate is below this


class Librarian(HandWritten):
    """Copying that gives cheap tables up on purpose.

    The village has room for two copies of only some tables. A single copy dies
    within about 11 generations anyway, so the cells of the cheapest single copies
    are worth more as second copies of dear tables. It sees what Specialists see.
    """

    def __init__(self, world: World, shelving: Shelving) -> None:
        super().__init__(world)
        self.shelving = shelving

    def holders(self) -> dict[int, list[int]]:
        held: dict[int, list[int]] = {}
        for cell in np.flatnonzero(self.bare >= 0).tolist():
            held.setdefault(int(self.bare[cell]), []).append(cell)
        return held

    def safe(self, cells: list[int]) -> bool:
        return bool((self.link[np.ix_(cells, cells)] < self.shelving.apart).any())

    def room(self, source: int, held: dict[int, list[int]], dear: set[int]) -> int | None:
        """The cheapest cell to overwrite whose fate is not that of the source."""
        apart = self.link[source] < self.shelving.apart
        own = self.bare[source]
        best, target = np.inf, None
        for cell in np.flatnonzero(apart).tolist():
            item = int(self.bare[cell])
            if item < 0:
                return cell
            if item == own:
                continue
            others = [c for c in held[item] if c != cell]
            if item not in dear:
                price = (1.0 if others else 2.0) + min(self.value[item], 99.0) / 100
            elif others and (self.safe(others) or not self.safe(held[item])):
                price = 0.0  # a spare copy that adds no safety
            else:
                continue
            if price < best:
                best, target = price, cell
        return target

    def repair(self) -> None:
        held = self.holders()
        ranked = sorted(held, key=lambda item: -self.value[item])
        dear = set(ranked[: self.shelving.protect])
        for item in ranked:
            if item not in held or self.safe(held[item]):
                continue
            source = held[item][0]
            if item in dear:
                cell = self.room(source, held, dear)
            else:  # the rest may only use cells that are blank
                blank = (self.bare < 0) & (self.link[source] < self.shelving.apart)
                cell = int(blank.argmax()) if blank.any() else None
            if cell is None:
                continue
            old = int(self.bare[cell])
            if old >= 0:
                held[old].remove(cell)
                if not held[old]:
                    del held[old]
            self.overwrite(cell, self.content[source], self.tags[source])
            self.messages += self.crossing(cell, [source])
            held[item].append(cell)

    def dream(self) -> None:
        """Everything was settled in repair."""

    def learn(self, table: int, item: int) -> None:
        """A new table takes a blank cell, else a spare copy, else a cheaper single one."""
        copies = self.copies()
        price = np.where(copies > 1, 1.0, 2.0) + np.minimum(self.worth(), 99.0) / 100
        price[self.bare < 0] = 0.0
        cell = int(price.argmin())
        if price[cell] < 2.0 or self.worth()[cell] < self.value[item]:
            self.overwrite(cell, table, 1 << item)


class KeepsPlain(Village):
    """The full rule, but sleep never erases the last plain copy of a table."""

    def grow(self, cell: int, risk: np.ndarray) -> tuple[float, list[int]]:
        if self.bare[cell] >= 0 and self.copies()[cell] == 1:
            return 0.0, []  # only sleep asks this of a cell that holds something
        return super().grow(cell, risk)


# --- arms ------------------------------------------------------------------------

LIBRARIAN_GRID = grid(protect=(24, 27, 30, 32, 34, 36), apart=(0.3, 0.6))
FULL = SHARED_RULE["full"]


def shared(arm: str, kind: type[Village] = Village, **cut) -> Callable[[World, dict], Village]:
    def make(world: World, config: dict) -> Village:
        thetas = MEMORY["thetas"][arm]
        theta = tuple(thetas[world.seed % len(thetas)])
        return kind(world, Policy(**SHARED_RULE[arm], **cut, **config, theta=theta))

    return make


def by_hand(arm: str) -> Callable[[World, dict], Village]:
    village, settings = HAND_WRITTEN[arm]
    return lambda world, config: village(world, settings(**config))


ARMS: dict[str, tuple[Callable[[World, dict], Village], list[dict]]] = {
    "full": (shared("full"), GRIDS["full"]),
    "no_sleep": (shared("full", sleep=False), GRIDS["full"]),
    "keeps_plain": (shared("full", KeepsPlain), GRIDS["full"]),
    "blind": (shared("blind"), GRIDS["blind"]),
    "blind_no_sleep": (shared("blind", sleep=False), GRIDS["blind"]),
    "copy": (shared("copy"), GRIDS["copy"]),
    "specialists": (by_hand("specialists"), GRIDS["specialists"]),
    "storage_rule": (by_hand("storage_rule"), GRIDS["storage_rule"]),
    "librarian": (lambda world, config: Librarian(world, Shelving(**config)), LIBRARIAN_GRID),
}

# The others keep the settings the author froze, to save time.
RETUNED = ("full", "librarian", "specialists", "no_sleep", "keeps_plain", "blind_no_sleep")


# --- worlds the author did not try -----------------------------------------------


def strata(world: World) -> World:
    """Fates cut across skulls: what dies together is a hidden group of six cells
    from anywhere, such as everything written on one kind of bark."""
    rng = np.random.default_rng([world.seed, 77])
    size, cells = world.regime.heads * world.regime.cells, world.regime.cells
    group = rng.permutation(size) // cells
    losses = tuple(
        np.flatnonzero((group == rng.integers(world.regime.heads)) | (rng.random(size) < FORGET))
        for _ in range(world.regime.gens)
    )
    return replace(world, losses=losses)


def plague(world: World) -> World:
    """As many deaths as before, but three unrelated heads at once every third generation."""
    rng = np.random.default_rng([world.seed, 78])
    regime = world.regime
    skull = np.arange(regime.heads * regime.cells) // regime.cells
    losses = []
    for t in range(regime.gens):
        gone = rng.random(len(skull)) < FORGET
        if t % 3 == 0:
            gone |= np.isin(skull, rng.choice(regime.heads, 3, replace=False))
        losses.append(np.flatnonzero(gone))
    return replace(world, losses=tuple(losses))


WORLDS = {
    "target": ("target", lambda world: world),
    "shifting": ("shifting", lambda world: world),
    "strata": ("target", strata),
    "plague": ("target", plague),
}


def live(arm: str, config: dict, place: str, seed: int) -> dict[str, float]:
    base, change = WORLDS[place]
    return ARMS[arm][0](change(make_world(REGIMES[base], seed)), config).run()


def tune(arm: str) -> tuple[dict, list[float]]:
    """The author's 12 settings, seeds and score, over full lives."""
    scores, seen = [], {}
    for config in ARMS[arm][1]:
        # Without sleep nothing reads ``hold``, so those lives would be identical.
        key = str({k: v for k, v in config.items() if "no_sleep" not in arm or k != "hold"})
        if key not in seen:
            lives = product(TUNE_SEEDS, ("target", "shifting"))
            seen[key] = round(float(np.mean([live(arm, config, w, s)["net"] for s, w in lives])), 4)
        scores.append(seen[key])
    return ARMS[arm][1][int(np.argmax(scores))], scores


def main(task: str) -> None:
    """Finished arms are kept, so an interrupted task goes on where it stopped."""
    book = json.loads(CHOICES.read_text()) if CHOICES.exists() else {}

    def save() -> None:
        CHOICES.write_text(json.dumps(book, indent=1) + "\n", encoding="utf-8")

    if task == "tune":
        for arm in RETUNED:
            if arm in book.get("configs", {}):
                continue
            config, scores = tune(arm)
            book.setdefault("configs", {})[arm] = config
            book.setdefault("tuning", {})[arm] = scores
            save()
            print(arm, max(scores), config, scores, flush=True)
        return
    configs = MEMORY["configs"] | book["configs"]
    for place, arm in product(("target", "shifting") if task == "fresh" else ("strata", "plague"), ARMS):
        done = book.setdefault("fresh", {}).setdefault(place, {})
        if arm in done:
            continue
        lives = [live(arm, configs[arm], place, s) for s in FRESH_SEEDS]
        done[arm] = {
            k: [round(x[k], 5) for x in lives] for k in ("net", "recall", "messages", "headless")
        }
        save()
        print(place, arm, {k: round(float(np.mean(v)), 3) for k, v in done[arm].items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
