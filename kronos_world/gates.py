"""Many runs side by side, comparisons paired by seed, and the requirements G1 to G8."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kronos_world import checkpoint
from kronos_world.minds import Arm, Mind, Plan, rest
from kronos_world.run import (
    ARMS,
    TICKS,
    WARMUP,
    Interval,
    Run,
    as_json,
    find_arm,
    from_json,
    interval,
    run,
)

ENDS = ("random", "oracle")
CHEAP = ("rule", "alone", "watch", "hermits", "tablets", "both", "imitator", "copy_rich")
CHEAP_REFERENCES = ("told_prior",)
HEAVY = ("table", "net", "net2", "told_pooled")
SHARED_MEMORY = ("table", "net", "net2")

Result = Mapping[str, object]
Results = Mapping[str, Mapping[int, Result]]  # arm -> seed -> result


def _job(job: tuple[Arm | str, int, int, int]) -> Result:
    arm, seed, ticks, warmup = job
    return run(arm, seed, ticks=ticks, warmup=warmup)


def run_many(
    arms: Iterable[str | Arm],
    seeds: Sequence[int],
    *,
    ticks: int = TICKS,
    warmup: int = WARMUP,
    workers: int = 1,
    store: Path | None = None,
    tell: Callable[[str], None] = lambda line: None,
) -> Results:
    """Every arm on every seed. With ``store``, finished runs are kept there and reused.

    A stored run is only reused if the settings of the arm and the code are unchanged; see
    ``checkpoint.code_version`` for what counts as the code.
    """
    chosen: dict[str, Arm] = {}
    for arm in map(find_arm, arms):
        if any(not _same(arm, other.get(arm.name, arm)) for other in (chosen, ARMS)):
            raise ValueError(f"there are two arms called {arm.name!r}")
        chosen.setdefault(arm.name, arm)
    found: dict[str, dict[int, Result]] = {name: {} for name in chosen}
    codes = {name: _version(arm) for name, arm in chosen.items()} if store is not None else {}
    if store is not None and store.exists():
        for line in _whole_lines(store):
            old = from_json(line)
            wanted = (codes.get(old["arm"]), ticks, warmup)
            if (old["code"], old["ticks"], old["warmup"]) == wanted and old["seed"] in seeds:
                found[old["arm"]][old["seed"]] = old
    jobs = [
        # Arms of this package travel by name, others have to be picklable.
        (name if ARMS.get(name) is arm else arm, seed, ticks, warmup)
        for name, arm in chosen.items()
        for seed in seeds
        if seed not in found[name]
    ]
    for result in _results(jobs, workers):
        found[result["arm"]][result["seed"]] = result
        if store is not None:
            with store.open("a", encoding="utf-8") as file:
                file.write(as_json({**result, "code": codes[result["arm"]]}) + "\n")
        tell(f"{result['arm']} {result['seed']}: {result['cpu_seconds']:.0f} CPU s")
    return found


def _same(one: Arm, other: Arm) -> bool:
    keys = (checkpoint.settings_key(arm.settings) for arm in (one, other))
    return one is other or (one.mind is other.mind and next(keys) == next(keys))


def _whole_lines(store: Path) -> list[str]:
    """The lines of a store, after removing one that a killed job left unfinished."""
    text = store.read_text(encoding="utf-8")
    whole = text[: text.rfind("\n") + 1]
    if whole != text:
        store.write_text(whole, encoding="utf-8")
    return whole.splitlines()


def _version(arm: Arm) -> str:
    settings = checkpoint.settings_key(arm.settings)
    code = checkpoint.code_version(arm.mind, arm.settings)
    return f"{code} {arm.mind.__qualname__} {settings}"


def _results(jobs: list, workers: int) -> Iterable[Result]:
    if workers <= 1 or len(jobs) <= 1:
        yield from map(_job, jobs)
        return
    # Forking after torch has started threads can hang.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context) as pool:
        yield from pool.map(_job, jobs)


def scores(results: Results, arm: str) -> np.ndarray:
    """Normalised score per seed, in the order of the seeds."""
    low, high, food = (
        np.array([run_["food"] for _, run_ in sorted(results[name].items())])
        for name in (*ENDS, arm)
    )
    return (food - low) / (high - low)


def values(results: Results, arm: str, name: str) -> np.ndarray:
    return np.array([run_[name] for _, run_ in sorted(results[arm].items())], float)


@dataclass(frozen=True)
class Gate:
    key: str
    requirement: str
    measured: str
    verdict: str  # pass (firm), pass, FAIL (firm), FAIL, too few seeds, or not measured


def judge(measured: Interval, line: float, at_most: bool = False) -> str:
    """The mean decides; it is firm when the whole interval is on one side of the line."""
    if measured.count < 2:
        return "too few seeds"
    if at_most:
        passed, firm = measured.mean <= line, measured.high <= line or measured.low > line
    else:
        passed, firm = measured.mean >= line, measured.low >= line or measured.high < line
    return ("pass" if passed else "FAIL") + (" (firm)" if firm else "")


class _Resting(Mind):
    def decide(self, person: int) -> Plan:
        return rest()


def gates(results: Results) -> list[Gate]:
    """The requirements of section 8, from the arms that were run."""
    score = {arm: scores(results, arm) for arm in results}
    found = []

    def gate(key: str, requirement: str, needs: Sequence[str], measure) -> None:
        missing = [arm for arm in needs if arm not in score]
        if missing:
            reason = f"needs {', '.join(missing)}"
            found.append(Gate(key, requirement, reason, "not measured"))
        else:
            found.append(Gate(key, requirement, *measure()))

    def gain(better: str, worse: str, line: float):
        measured = interval(score[better] - score[worse])
        return f"{better} - {worse} = {measured}", judge(measured, line)

    def g1():
        measured = interval(score["rule"])
        return f"rule = {measured}", judge(measured, 0.4, at_most=True)

    def g4():
        measured = {arm: interval(score[arm]) for arm in SHARED_MEMORY}
        best = max(measured, key=lambda arm: measured[arm].mean)
        return f"strongest, {best} = {measured[best]}", judge(measured[best], 0.8, at_most=True)

    gate("G1", "a fixed rule scores at most 0.4", ["rule"], g1)
    gate("G2", "learning adds 0.15", ["alone", "rule"], lambda: gain("alone", "rule", 0.15))
    gate("G3", "others add 0.15", ["watch", "alone"], lambda: gain("watch", "alone", 0.15))
    gate("G4", "simple social learners score at most 0.8", SHARED_MEMORY, g4)
    gate(
        "G5",
        "a life is too short: people who cannot watch stay below their neighbours",
        ["hermits"],
        lambda: _hermits(results),
    )
    gate(
        "G6",
        "records help those who cannot watch",
        ["tablets", "alone"],
        lambda: gain("tablets", "alone", 0.0),
    )
    gate(
        "G6",
        "but are worse than a free, perfect memory",
        ["table", "tablets"],
        lambda: gain("table", "tablets", 0.0),
    )
    gate(
        "G6",
        "reported only: records where people can watch",
        ["both", "watch"],
        lambda: (gain("both", "watch", 0.0)[0], "no line"),
    )

    dearest = max(results, key=lambda arm: _cpu(results, arm).max())
    cost = _cpu(results, dearest).max()
    complete = "" if set(HEAVY) <= set(results) else ", heavy arms not all run"
    found.append(
        Gate(
            "G7",
            "at most 30 CPU seconds per 1,000 ticks",
            f"dearest run, {dearest}: {cost:.1f}{complete}",
            "pass" if cost <= 30 else "FAIL",
        )
    )
    seed = min(results[ENDS[0]])
    idle = sum(Run(Arm("resting", _Resting), seed).advance(500).record.food)
    found.append(
        Gate(
            "G8",
            "no reward for standing still",
            f"food made by a resting village in 500 ticks: {idle:g}",
            "pass" if idle == 0 else "FAIL",
        )
    )
    return found


def _cpu(results: Results, arm: str) -> np.ndarray:
    return values(results, arm, "cpu_seconds") * 1000 / values(results, arm, "ticks")


def _hermits(results: Results) -> tuple[str, str]:
    """Hermits against neighbours of the same age, at the age where hermits do best."""
    low, high = (values(results, arm, "food")[:, None] for arm in ENDS)
    runs = [run_ for _, run_ in sorted(results["hermits"].items())]
    food = np.array([run_["age_food"] for run_ in runs])
    ticks = np.array([run_["age_ticks"] for run_ in runs])
    rate = food / np.maximum(ticks, 1)
    neighbours, hermits = ((rate[:, group] - low) / (high - low) for group in (0, 1))
    # The last band holds few people.
    band = int(hermits.mean(0)[:-1].argmax())
    enough = ticks[:, 1, band] > 200
    gap = interval((neighbours - hermits)[enough, band])
    ages = f"{band * 200}-{(band + 1) * 200}"
    return f"neighbours - hermits aged {ages} = {gap}", judge(gap, 0.0)


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def format_scores(results: Results) -> str:
    """One line per arm: score and what is reported next to it, and what it breaks."""
    rows = []
    for name, by_seed in results.items():
        mean = {
            key: values(results, name, key).mean()
            for key in ("population", "waste", "hunger_deaths", "children")
        }
        opening = values(results, name, "opening")
        opening = opening[~np.isnan(opening)]
        counted, new = (values(results, name, key).sum() for key in ("opening_pits", "new_pits"))
        first = next(iter(by_seed.values()))
        passed = [
            f"{values(results, name, key).mean():.0f} {what}"
            for key, what in (("gift_numbers", "given"), ("testament_numbers", "left"))
            if values(results, name, key).any()
        ]
        rows.append(
            (
                name,
                str(interval(scores(results, name))),
                f"{opening.mean():.3f} (n={len(opening)})" if len(opening) else "-",
                f"{counted:.0f} of {new:.0f}",
                f"{mean['population']:.0f}",
                f"{mean['waste']:.0%}",
                f"{mean['hunger_deaths']:.0%}",
                f"{mean['children']:.0f}",
                ", ".join(passed) or "nothing",
                str(first["breaks_physics"]) or "no",
            )
        )
    header = (
        "arm",
        "score",
        "opening score",
        "new pits counted in it",
        "people",
        "waste",
        "deaths from hunger",
        "children",
        "numbers passed between lives",
        "breaks the physics",
    )
    return table(header, rows)
