"""Which culture each arm lives by, and what a run measures."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from . import controls as c
from .mechanism import CaseLaw, Culture, LawSettings, Village
from .world import Settings, World, make_world, reactive_score

# Chosen by tune.py on seeds 100 to 105; the record is in docs/lab/case_law.md.
LAW = LawSettings()
ASKING = replace(LAW, anywhere=True, agreed=0.6)
MORE_MEMORY = replace(LAW, memory=LAW.memory * 3 // 2)

ARMS: dict[str, Callable[[], Culture] | None] = {
    "case_law": lambda: CaseLaw(LAW),
    "random_case": lambda: c.RandomCase(LAW),
    "fossil": lambda: c.Fossil(LAW),
    "fossil_x1.5": lambda: c.Fossil(MORE_MEMORY),
    "apprentice": lambda: c.Apprentice(ASKING),
    "archive": lambda: c.Archive(questions=200),
    "frozen": lambda: c.Frozen(LAW),
    "no_overruling": lambda: c.NoOverruling(LAW),
    "one_voice": lambda: c.OneVoice(LAW),
    "oracle": c.Oracle,
    "reactive": None,
}
FULL = Settings()
SMOKE = Settings(tasks=6, generations=12, seasons=(4,), trials=60)


def recovery(world: World, scores: list[float]) -> float:
    """Harvest 12 to 14 generations after each change, against the level before the first.

    Against the level just before each change, a village that never recovers from the
    first one would look healthy.
    """
    first = world.seasons[0]
    before = float(np.mean(scores[first // 2 : first]))
    after = [np.mean(scores[turn + 12 : turn + 15] or scores[-3:]) for turn in world.seasons]
    return float(np.mean(after)) / before if before > 0.01 else 0.0


def live(
    culture: Culture, world: World, seed: int, dwell: type[Village] = Village
) -> dict[str, float]:
    village = dwell(world, culture, seed)
    scores = village.live()
    judged = scores[len(scores) // 2 :]
    out = {"harvest": float(np.mean(judged)), "last10": float(np.mean(scores[-10:]))}
    for kind, seen in village.right.items():
        out[f"{kind}_fidelity"] = float(np.mean(seen)) if seen else 0.0
    if world.seasons:
        out["recovery"] = recovery(world, scores)
    return out


# The still world is a second measurement, run only for the arms it is reported for.
ALSO_STILL = ("case_law", "random_case", "fossil", "apprentice", "archive")


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    settings = FULL if scale == "full" else SMOKE
    turning = make_world(seed, settings)
    build = ARMS[arm]
    if build is None:
        return {"harvest": reactive_score(turning)}
    out = live(build(), turning, seed)
    if arm in ALSO_STILL:
        still = make_world(seed, replace(settings, seasons=()))
        calm = live(build(), still, seed)
        for metric in ("harvest", "neural_fidelity"):
            out[f"{metric}_still"] = calm[metric]
    return out
