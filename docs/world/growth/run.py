"""python run.py DESIGN SEEDS ARMS OUT     e.g. python run.py room 100-107 rule,alone out.jsonl

Appends one line per run and skips runs already in OUT. DESIGN is a name in DESIGNS or settings such as "N=200,land=4"."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from minds import make
from valley import Land, Valley

DESIGNS = {
    "old": dict(),
    "room": dict(N=200),
    "crowded": dict(N=500, feeds=6, whole_roots=True),  # the frozen design
}
TICKS, WARM_UP = 10_000, 4_000
LIVES_FROM, LIVES_TO = 2_000, 8_600  # births in this span are complete lives by the end
YOUNG, GROWN = 100, 300  # knowledge is measured between these ages, children after the second
CANNOT_WATCH = 8  # in the arm `hermits`, every eighth place


def settings(design):
    if design in DESIGNS:
        return DESIGNS[design]
    return eval(f"dict({design})")


def better_half_ratio(knowledge, children):
    """Children of the better half over children of the worse half, and the rank correlation."""
    from scipy.stats import spearmanr

    if len(knowledge) < 20 or children.sum() == 0:
        return None, None
    top = knowledge > np.median(knowledge)
    ratio = (children[top].mean() + 0.02) / (children[~top].mean() + 0.02)
    correlation = spearmanr(knowledge, children)[0] if children.std() and knowledge.std() else 0.0
    return float(ratio), float(correlation)


def run(design, arm, seed, ticks=TICKS, warm_up=WARM_UP):
    config = Land(**settings(design))
    valley = Valley(seed, config)
    mind = make(arm, valley, seed)
    places = config.N
    started = time.process_time()

    life = np.arange(places)  # number of the life now in each place
    birth, place, children, late_children, lived = [-1] * places, list(range(places)), [0] * places, [0] * places, [0] * places
    pots_life, pots_tick, pots_rate = [], [], []
    made, people, ground = np.zeros(ticks), np.zeros(ticks), np.zeros(ticks)
    starved = aged_out = infants = 0
    wasted_before = births_before = migrants_before = 0
    for tick in range(ticks):
        if tick == warm_up:
            wasted_before, births_before, migrants_before = valley.wasted, valley.births, valley.migrants
        age = valley.age.copy()
        news, born = valley.step(*mind.act())
        mind.after(news, born)
        made[tick], people[tick], ground[tick] = valley.made.sum(), valley.alive.sum(), valley.ground.mean()

        in_youth = (age[valley.cooks] >= YOUNG) & (age[valley.cooks] < GROWN)
        pots_life.append(life[valley.cooks[in_youth]])
        pots_rate.append(valley.cooks_rate[in_youth])
        pots_tick.append(np.full(int(in_youth.sum()), tick))
        for q in np.flatnonzero(valley.just_died):
            lived[life[q]] = int(valley.age[q])
        if tick >= warm_up:
            starved += int(valley.starved.sum())
            aged_out += int(valley.aged_out.sum())
            infants += int((valley.starved & (valley.age < 200)).sum())
        for q, parent in born:
            if parent >= 0:
                children[life[parent]] += 1
                late_children[life[parent]] += int(valley.age[parent] >= GROWN)
        for q, _ in born:
            life[q] = len(birth)
            birth.append(tick)
            place.append(q)
            children.append(0)
            late_children.append(0)
            lived.append(0)
    if hasattr(mind, "close"):
        mind.close()

    birth, place, children, late_children, lived = map(np.array, (birth, place, children, late_children, lived))
    counted = (birth >= LIVES_FROM) & (birth < LIVES_TO)
    who, rate = np.concatenate(pots_life), np.concatenate(pots_rate)
    block = np.concatenate(pots_tick) // 500
    usual = np.bincount(block, rate) / np.maximum(np.bincount(block), 1) if len(block) else np.zeros(1)
    pots = np.bincount(who, minlength=len(birth))
    knowledge = np.bincount(who, rate / usual[block], len(birth)) / np.maximum(pots, 1)
    grown = counted & (lived >= GROWN) & (pots >= 5)
    ratio, correlation = better_half_ratio(knowledge[grown], late_children[grown])
    apart = place % CANNOT_WATCH == 0

    def per_life(mask):
        mask = mask & counted
        return dict(lives=int(mask.sum()), children=int(children[mask].sum()), days=int(lived[mask].sum()))

    after = slice(warm_up, None)
    return dict(
        design=design, arm=arm, seed=seed,
        food=made[after].mean(), people=people[after].mean(), ground=ground[after].mean(),
        thirds=[part.mean() for part in np.array_split(made[after], 3)],
        course=people.reshape(-1, 100).mean(1).round(1).tolist(),
        starved=starved, aged_out=aged_out, infants=infants,
        wasted=(valley.wasted - wasted_before) / max(made[after].sum(), 1e-9),
        births=valley.births - births_before, migrants=valley.migrants - migrants_before,
        better_half=ratio, correlation=correlation, grown_lives=int(grown.sum()),
        eighth=per_life(apart), others=per_life(~apart),
        pits=valley.npit, pots=valley.pots, cpu=time.process_time() - started,
    )


def seeds_of(text):
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def main():
    design, seeds, names, out = sys.argv[1:5]
    out = Path(out)
    done = set()
    if out.exists():
        done = {(r["design"], r["arm"], r["seed"]) for r in map(json.loads, out.open())}
    for arm in names.split(","):
        for seed in seeds_of(seeds):
            if (design, arm, seed) in done:
                continue
            result = run(design, arm, seed)
            with out.open("a") as file:
                file.write(json.dumps(result, default=float) + "\n")
            print(design, arm, seed, f"food {result['food']:.3f} people {result['people']:.0f} cpu {result['cpu']:.0f}", flush=True)


if __name__ == "__main__":
    main()
