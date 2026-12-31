"""One valley at a time: villages, sets of pots, fits. Results are kept, so a run can resume.

    python -m kronos_lab.experiments.price_of_copying.pieces FOLDER FIRST LAST [craft|garden]

A piece is a plain table {arm: {metric: value or list}}. It holds what was measured and no
verdict. Its file name carries a mark of the code that made it, so a piece made by other
code is never read.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from kronos_lab.core import HELD_OUT_SEED
from kronos_lab.experiments.price_of_copying import craft, garden, ordinary, pots as sets, score
from kronos_lab.experiments.price_of_copying.fitter import NUMBERS, PRIOR_MEAN, PRIOR_SD, Fitter, add_up, truth
from kronos_lab.experiments.price_of_copying.rule import MAIN_POTS

LENGTH = 3000  # ticks: about two and a half lives, some 17,000 pots
# The search and the draw of 1,500 pots add noise, so arms that carry claims are drawn four times.
REPEATS = {"copiers_0": 4, "copiers_100": 4, "varied_good": 4}
FEW = 2
UNSEEN_PITS = 24
ROUNDING = 0.01  # error of the fitter's own arithmetic in log food; matters beyond 400 repeats
# Every arm is studied in the first valleys, the arms that carry claims in all of them.
EVERY_ARM = 48
KEPT = ("knowledge", "coverage", "doubt_near", "doubt_odd")
SHARES = {"copiers_0": 0.0, "copiers_25": 0.25, "copiers_50": 0.5, "copiers_75": 0.75,
          "copiers_100": 1.0}
CODE = ("craft.py", "fitter.py", "garden.py", "ordinary.py", "pieces.py", "pots.py", "score.py")


def _mark() -> str:
    here = Path(__file__).parent
    return hashlib.sha256(b"".join((here / name).read_bytes() for name in CODE)).hexdigest()[:10]


MARK = _mark()  # taken when the code is loaded, not when a piece is finished

# --- Craft -------------------------------------------------------------------------


def craft_piece(seed: int) -> dict[str, dict]:
    number = craft.valley(seed)
    rng = np.random.default_rng([number, 71])
    runs = {arm: craft.live(number, LENGTH, share) for arm, share in SHARES.items()}
    runs["copy_anybody"] = craft.live(number, LENGTH, 1.0, whom="anybody")
    looks = {pit: look for run in runs.values() for pit, look in run.looks.items()}
    quota = sets.quotas([run.pots for run in runs.values()], MAIN_POTS)
    test = score.exam(number, UNSEEN_PITS)
    several = [make_sets(number, runs, quota, rng) for _ in range(max(REPEATS.values()))]
    piece = {arm: average([study(number, main[arm], looks, test, search=i)
                           for i, main in enumerate(several[: REPEATS.get(arm, FEW)])])
             for arm in several[0] if arm in REPEATS or seed < HELD_OUT_SEED + EVERY_ARM}
    main = several[0]
    for arm in runs.keys() & piece.keys():
        run = runs[arm]
        piece[arm] |= {"food": run.food / run.best, "eaten": len(run.pots), "best": run.best,
                       "watching": run.watching, "alive": run.alive}
    if seed >= HELD_OUT_SEED + EVERY_ARM:
        return piece
    physics = craft.physics_at(number, 0, False)
    for arm in REPEATS:  # is it in the pots, or was it not found?
        fitter = Fitter(add_up(main[arm], looks))
        helped = fitter.fit_from(true_point(physics, fitter), number)
        piece[arm]["in_the_pots"] = score.opening(helped.numbers, helped.cloud, test)["free"]
        piece[arm]["net"] = ordinary.net_opening(main[arm], looks, test, number)
    for arm in REPEATS:
        rough = ordinary.descent(main[arm], looks, number)
        piece[arm]["descent"] = score.opening(rough, np.repeat(rough[None], 32, 0), test)["free"]
    for arm in SHARES:  # equal time: everything the village ate in the run
        whole = study(number, runs[arm].pots, looks, test, floor=ROUNDING)
        piece[arm] |= {f"whole_{k}": whole[k] for k in KEPT}
    exact, start = truth(physics), np.random.default_rng([number, 72])
    prior = PRIOR_MEAN + PRIOR_SD * start.standard_normal((32, NUMBERS))
    piece["told"] = {"knowledge": score.opening(exact, np.repeat(exact[None], 32, 0), test)["free"]}
    piece["no_pots"] = {"knowledge": score.opening(PRIOR_MEAN, prior, test)["free"]}
    piece |= null_piece(number, prior)
    return piece


def make_sets(number: int, runs, quota, rng) -> dict:
    """One set of pots of every arm, all with the same pits and pots per pit."""
    main = {arm: sets.matched(run.pots, quota, rng) for arm, run in runs.items()}
    village = main["copiers_100"]
    main["random"] = sets.at_random(number, village, rng)
    varied = sets.distinct_per_pit(main["random"])
    main["narrow_random"] = sets.narrow(number, village, rng)
    main["changed"] = sets.changed(number, village, varied, rng)
    main["varied_good"] = sets.varied_and_good(number, village, varied, rng)
    return main


def average(studies: list[dict]) -> dict:
    out = {k: np.mean([one[k] for one in studies], 0).tolist() for k in studies[0]}
    return out | {"each": [one["knowledge"] for one in studies]}


def null_piece(number: int, prior: np.ndarray) -> dict[str, dict]:
    """The same two villages where treatments act differently at every pit."""
    rng, test = np.random.default_rng([number, 73]), score.exam(number, UNSEEN_PITS, null=True)
    runs = {f"null_{arm}": craft.live(number, LENGTH, SHARES[arm], null=True)
            for arm in ("copiers_0", "copiers_100")}
    looks = {pit: look for run in runs.values() for pit, look in run.looks.items()}
    quota = sets.quotas([run.pots for run in runs.values()], MAIN_POTS)
    before = score.opening(PRIOR_MEAN, prior, test)["free"]
    piece = {}
    main = {arm: sets.matched(run.pots, quota, rng) for arm, run in runs.items()}
    main["null_random"] = sets.at_random_null(number, main["null_copiers_100"], rng)
    for arm, pots in main.items():
        fit = Fitter(add_up(pots, looks)).fit(number)
        after = score.opening(fit.numbers, fit.cloud, test)["free"]
        piece[arm] = {"knowledge": after, "gain": after - before,
                      "coverage": sets.as_list(sets.craft_coverage(pots))}
    return piece


def true_point(physics, fitter: Fitter) -> np.ndarray:
    roots = [physics.pit(int(p))[0] for p in fitter.e.pits]
    return np.concatenate([truth(physics), *roots]).astype(float)


def study(number: int, pots, looks, test, floor: float = 0.0, search: int = 0) -> dict:
    """What instrument 1 gets out of a set of pots, and what the pots cover."""
    fitter = Fitter(add_up(pots, looks), floor)
    fit = fitter.fit(number + search)
    share = score.opening(fit.numbers, fit.cloud, test)
    exact = true_point(craft.physics_at(number, 0, False), fitter)
    open_ = score.openness(fitter.doubt_left(exact), test)
    return {
        "knowledge": share["free"], "near": share["near"], "odd": share["odd"],
        "doubt_near": open_["near"], "doubt_odd": open_["odd"],
        "agree": float((fit.starts < fit.starts.min() + 5).mean()),
        "short_of_truth": fit.misfit - fitter.descend(exact, 50)[1],
        "coverage": sets.as_list(sets.craft_coverage(pots)),
        "success": float(pots.food.mean()),
    }


# --- the linear garden ---------------------------------------------------------------


def garden_piece(seed: int) -> dict[str, dict]:
    valley = garden.Valley(seed, garden.Garden())
    rng = np.random.default_rng([valley.seed, 71])
    runs = {arm: garden.live(valley, share) for arm, share in SHARES.items()}
    runs["copy_anybody"] = garden.live(valley, 1.0, whom="anybody")
    quota = sets.quotas(list(runs.values()), MAIN_POTS)
    several = []
    for _ in range(max(REPEATS.values())):
        main = {arm: sets.matched(run, quota, rng) for arm, run in runs.items()}
        village = main["copiers_100"]
        varied = main["random"] = garden.at_random(valley, village, rng)
        main["narrow_random"] = garden.narrow(valley, village, rng)
        main["changed"] = garden.changed(valley, village, varied, rng)
        main["varied_good"] = garden.varied_and_good(valley, village, varied, rng)
        several.append({arm: garden_study(valley, pots) for arm, pots in main.items()})
    piece = {arm: average([one[arm] for one in several]) for arm in several[0]}
    for arm, run in runs.items():
        piece[arm]["food"] = run.share
    for arm in SHARES:
        piece[arm] |= {f"whole_{k}": v for k, v in garden_study(valley, runs[arm]).items()}
    empty = garden.Valley(seed, garden.Garden(null=True))
    lives = {f"null_{arm}": garden.live(empty, SHARES[arm]) for arm in ("copiers_0", "copiers_100")}
    quota = sets.quotas(list(lives.values()), MAIN_POTS)
    pots = {arm: sets.matched(run, quota, rng) for arm, run in lives.items()}
    pots["null_random"] = garden.at_random(empty, pots["null_copiers_100"], rng)
    for arm, some in pots.items():
        told = garden_study(empty, some)
        piece[arm] = told | {"gain": told["knowledge"] - told["inborn"]}
    return piece


def garden_study(valley, pots) -> dict:
    return garden.lesson(valley, pots) | {"coverage": sets.as_list(garden.garden_coverage(pots))}


# --- keeping the pieces ----------------------------------------------------------------

MAKERS = {"craft": craft_piece, "garden": garden_piece}


def folder() -> Path:
    named = os.environ.get("PRICE_OF_COPYING_PIECES")
    return Path(named) if named else Path(__file__).parent / "pieces"


def piece(world: str, seed: int, keep: bool = True) -> dict[str, dict]:
    path = folder() / f"{world}-{seed}-{MARK}.json"
    if path.exists():
        return json.loads(path.read_text("utf-8"))["arms"]
    begun = time.process_time()
    arms = MAKERS[world](seed)
    if keep:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"world": world, "seed": seed, "arms": arms,
                           "cpu_seconds": round(time.process_time() - begun, 1)})
        half = path.with_suffix(".part")
        half.write_text(text, encoding="utf-8")
        half.replace(path)
    return arms


if __name__ == "__main__":
    os.environ["PRICE_OF_COPYING_PIECES"] = sys.argv[1]
    for one in range(int(sys.argv[2]), int(sys.argv[3])):
        for kind in sys.argv[4:] or MAKERS:
            began = time.process_time()
            piece(kind, one)
            print(kind, one, round(time.process_time() - began, 1), flush=True)
