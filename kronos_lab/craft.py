"""Experiments in the valley of Craft: fresh valleys, and no rival forgotten.

``craft_experiment`` builds an ordinary ``Experiment``. It adds the rivals that every new
mind has to beat; leaving one out needs a reason, which the report then prints.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from kronos_lab.core import Claim, Experiment
from kronos_world.minds import Arm
from kronos_world.rivals import RIVALS
from kronos_world.run import ARMS, TICKS, WARMUP, find_arm, run, scale_ends, score
from village_sim.rng import stable_seed

STRONGEST_SHARED = "net2"
# Everything that respects the physics, the crude copier that section 9 of the design lists
# with them, and the strongest use of a free shared memory.
DEFAULT_RIVALS = (
    *(name for name, arm in RIVALS.items() if arm.legal),
    "copy_rich",
    STRONGEST_SHARED,
)
FULL_SEEDS = 48  # valleys differ a lot; see section 11 of the design
SMOKE_TICKS, SMOKE_WARMUP = 600, 200


def valley_seed(key: str, seed: int) -> int:
    """The valley an experiment meets for a lab seed.

    The lab always starts at seed 1000, and Craft was tuned while looking at valleys
    there. Every experiment gets valleys of its own instead.
    """
    return stable_seed("craft", key, seed)


def missing_rivals(experiment: Experiment) -> list[str]:
    """Default rivals that are neither an arm nor named as left out in the question."""
    return [
        name
        for name in DEFAULT_RIVALS
        if name not in experiment.arms and _left_out(name) not in experiment.question
    ]


def _left_out(name: str) -> str:
    return f"Left out: {name}, because "


def craft_experiment(
    key: str,
    title: str,
    question: str,
    arms: Sequence[str | Arm],
    claims: Sequence[Claim],
    full_seeds: int = FULL_SEEDS,
    without: Mapping[str, str] | None = None,
) -> Experiment:
    """An experiment on Craft with the default rivals added to its arms.

    ``without`` maps a default rival to the reason for leaving it out. Metrics are
    ``score`` (0 = random, 1 = oracle in the same valley) and what is reported next to it;
    the opening score exists in full runs only.
    """
    without = dict(without or {})
    chosen: dict[str, Arm] = {}
    for arm in map(find_arm, arms):
        if arm.name in chosen or (arm.name in ARMS and ARMS[arm.name] != arm):
            raise ValueError(f"there are two arms called {arm.name!r}")
        chosen[arm.name] = arm
    for name, reason in without.items():
        if name not in DEFAULT_RIVALS:
            raise ValueError(f"{name!r} is not a default rival")
        if name in chosen or not reason.strip():
            raise ValueError(f"{name!r} is an arm, or is left out without a reason")
    for name in DEFAULT_RIVALS:
        if name not in without:
            chosen.setdefault(name, ARMS[name])

    notes = [f"{_left_out(name)}{reason.strip()}." for name, reason in without.items()]
    notes += [
        f"{arm.name} breaks the physics: {arm.breaks_physics}."
        for arm in chosen.values()
        if not arm.legal
    ]

    def run_arm(arm: str, seed: int, scale: str) -> dict[str, float]:
        full = scale == "full"
        length = (TICKS, WARMUP) if full else (SMOKE_TICKS, SMOKE_WARMUP)
        valley = valley_seed(key, seed)
        result = run(chosen[arm], valley, ticks=length[0], warmup=length[1])
        names = ["food", "population", "waste", "hunger_deaths", "children"]
        names += ["gift_numbers", "testament_numbers"]
        names += ["opening", "opening_later", "opening_any"] if full else []
        return {
            "score": score(result["food"], scale_ends(valley, *length)),
            **{name: float(result[name]) for name in names},
        }

    return Experiment(
        key=key,
        title=title,
        question=" ".join([question, *notes]),
        arms=tuple(chosen),
        claims=tuple(claims),
        run=run_arm,
        full_seeds=full_seeds,
    )
