"""The contract every experiment obeys.

An idea is a set of arms (the full mechanism, its ablations, strong simple
controls) and a set of claims with thresholds. Claims are frozen to disk before
the full run, the full run uses seeds that tuning never saw, and the verdict is
computed here rather than written by the author. One refuted claim kills the idea.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t as student_t

HELD_OUT_SEED = 1000  # seeds below this are for tuning
SMOKE_SEEDS = 2
Run = Callable[[str, int, str], Mapping[str, float]]


class NotFrozenError(RuntimeError):
    """The claims were not fixed before the full run, or were changed since."""


@dataclass(frozen=True)
class Claim:
    """``contender`` beats ``opponent`` on ``metric`` by at least ``min_gain``.

    Without an opponent, ``min_gain`` is an absolute bound: a minimum when higher
    is better, a maximum when lower is better.
    """

    name: str
    metric: str
    contender: str
    opponent: str | None
    min_gain: float
    higher_is_better: bool = True


@dataclass(frozen=True)
class Verdict:
    name: str
    status: str  # supported, refuted or undecided
    gain: float
    ci_low: float
    ci_high: float
    min_gain: float
    seeds: int


@dataclass(frozen=True)
class Experiment:
    """``run(arm, seed, scale)`` returns metrics; scale is "smoke" or "full".

    It must be a pure function of its arguments, and the same seed must give every
    arm the same world, because arms are compared seed by seed.
    """

    key: str
    title: str
    question: str
    arms: tuple[str, ...]
    claims: tuple[Claim, ...]
    run: Run
    full_seeds: int = 16

    def __post_init__(self) -> None:
        for claim in self.claims:
            for arm in (claim.contender, claim.opponent):
                if arm is not None and arm not in self.arms:
                    raise ValueError(f"claim {claim.name!r} names unknown arm {arm!r}")


def judge(claim: Claim, values: Mapping[str, Sequence[float]]) -> Verdict:
    """Compare the 95% interval of the paired gain with the claimed minimum."""
    sign = 1.0 if claim.higher_is_better else -1.0
    contender = values[claim.contender]
    if claim.opponent is None:
        gains = [sign * v for v in contender]
        needed = sign * claim.min_gain
    else:
        pairs = zip(contender, values[claim.opponent], strict=True)
        gains = [sign * (a - b) for a, b in pairs]
        needed = claim.min_gain
    n, centre = len(gains), mean(gains)
    if n < 2:
        half = math.inf
    else:
        half = float(student_t.ppf(0.975, n - 1)) * stdev(gains) / math.sqrt(n)
    low, high = centre - half, centre + half
    if low >= needed:
        status = "supported"
    elif high < needed:
        status = "refuted"
    else:
        status = "undecided"
    return Verdict(claim.name, status, centre, low, high, needed, n)


def _claims_json(experiment: Experiment) -> list[dict]:
    return [asdict(claim) for claim in experiment.claims]


def freeze(experiment: Experiment, folder: Path) -> Path:
    """Write the claims down before the full run. They can never be overwritten."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "claims.json"
    payload = {
        "key": experiment.key,
        "full_seeds": experiment.full_seeds,
        "claims": _claims_json(experiment),
    }
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return path


def _check_frozen(experiment: Experiment, folder: Path) -> None:
    path = folder / "claims.json"
    if not path.exists():
        raise NotFrozenError(f"freeze the claims of {experiment.key!r} first")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if (
        frozen["claims"] != _claims_json(experiment)
        or frozen["full_seeds"] != experiment.full_seeds
    ):
        raise NotFrozenError(f"claims of {experiment.key!r} changed after freezing")


def _overall(verdicts: Sequence[Verdict]) -> str:
    statuses = {verdict.status for verdict in verdicts}
    if "refuted" in statuses:
        return "killed"
    return "undecided" if "undecided" in statuses or not statuses else "survived"


def run_experiment(experiment: Experiment, scale: str, folder: Path) -> dict:
    """Run every arm on the same seeds. Only a full run is saved and counts."""
    if scale not in ("smoke", "full"):
        raise ValueError(f"unknown scale {scale!r}")
    if scale == "full":
        _check_frozen(experiment, folder)
        seeds = [HELD_OUT_SEED + i for i in range(experiment.full_seeds)]
    else:
        seeds = list(range(SMOKE_SEEDS))
    started = time.process_time()
    per_arm: dict[str, dict[str, list[float]]] = {}
    for arm in experiment.arms:
        series: dict[str, list[float]] = {}
        for seed in seeds:
            for metric, value in experiment.run(arm, seed, scale).items():
                if not math.isfinite(value):
                    raise ValueError(f"{arm} seed {seed}: {metric} is {value}")
                series.setdefault(metric, []).append(float(value))
        per_arm[arm] = series
    verdicts = [
        judge(claim, {arm: per_arm[arm].get(claim.metric, []) for arm in per_arm})
        for claim in experiment.claims
    ]
    report = {
        "key": experiment.key,
        "title": experiment.title,
        "question": experiment.question,
        "scale": scale,
        "seeds": seeds,
        "verdict": _overall(verdicts) if scale == "full" else "smoke only",
        "claims": [asdict(verdict) for verdict in verdicts],
        "arms": per_arm,
        "cpu_seconds": round(time.process_time() - started, 1),
    }
    if scale == "full":
        (folder / "result.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    return report


def format_report(report: Mapping) -> str:
    lines = [f"# {report['title']}: {report['verdict']}", "", report["question"], ""]
    metrics = sorted({m for series in report["arms"].values() for m in series})
    lines += ["| arm | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
    for arm, series in report["arms"].items():
        cells = [
            f"{mean(series[m]):.4g} (sd {stdev(series[m]) if len(series[m]) > 1 else 0:.2g})"
            if m in series
            else ""
            for m in metrics
        ]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "| claim | status | gain | 95% CI | needed |", "|---|---|---|---|---|"]
    lines += [
        f"| {c['name']} | {c['status']} | {c['gain']:.4g} "
        f"| [{c['ci_low']:.4g}, {c['ci_high']:.4g}] | {c['min_gain']:.4g} |"
        for c in report["claims"]
    ]
    lines += ["", f"{len(report['seeds'])} seeds, {report['cpu_seconds']} CPU seconds."]
    return "\n".join(lines)
