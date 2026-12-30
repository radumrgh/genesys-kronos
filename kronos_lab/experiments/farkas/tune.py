"""Tuning, on seeds below 1000 only: python -m kronos_lab.experiments.farkas.tune

Every tunable arm gets six configurations on the same twelve villages, judged by
regret. A second round of four goes to the Farkas mind (when and how to quote,
judged by how many brains accept the quote) and, to keep the budgets equal, to its
rival, robust regression. Alarm
thresholds, for proofs and for the statistical control alike, are 1.05 times the
highest reading in the full lives of sixty honest villages.
"""

from __future__ import annotations

import copy

import numpy as np

from kronos_lab.experiments.farkas.arms import ARMS, Arm, live
from kronos_lab.experiments.farkas.settings import SETTINGS
from kronos_lab.experiments.farkas.world import build_society

CALIBRATION = range(100, 160)
TUNING = range(200, 212)
SAFETY = 1.05
RIDGES = (None, 0.005, 0.02, 0.05, 0.1, 0.3)
INF = float("inf")


def calibrated(arm: Arm, settings: dict, gauges: dict) -> dict[str, float]:
    readings: dict[str, list[float]] = {name: [] for name in gauges}

    def watch(mind) -> None:
        for name, gauge in gauges.items():
            readings[name].append(gauge(mind))

    for seed in CALIBRATION:
        live(build_society(seed, "honest"), arm, settings, watch)
    for name, values in readings.items():
        q = np.quantile(values, [0.5, 0.95, 0.99])
        print(f"calibration {name}: median {q[0]:.3f} 95% {q[1]:.3f} 99% {q[2]:.3f} "
              f"max {max(values):.3f}", flush=True)
    return {name: round(SAFETY * max(values), 3) for name, values in readings.items()}


def alarm_of(ridge: float) -> float:
    plain = {**SETTINGS, "robust": {"ridge": ridge, "scale": INF, "threshold": INF}}
    return calibrated(ARMS["robust"], plain, {"alarm": lambda m: m.alarm})["alarm"]


def configurations() -> dict[str, list[dict]]:
    size = calibrated(ARMS["no_proof"], SETTINGS, {
        "radius": lambda m: float(np.sqrt(2 * m.tension)),
        "ratio": lambda m: float(np.sqrt(2 * m.tension)) / m.own_need(),
    })
    farkas = [
        {"radius": size["radius"], "own_ratio": own, "check": check, "ripe": 1.5, "margin": 1.3}
        for own in (None, size["ratio"]) for check in ("residual", "quote", "multiplier")
    ]
    robust = []
    for ridge in (0.02, 0.1):
        alarm = alarm_of(ridge)
        robust += [{"ridge": ridge, "scale": s, "threshold": alarm} for s in (0.05, 0.1, 0.3)]
    return {
        "farkas": farkas,
        "robust": robust,
        "solo": [{"ridge": r} for r in RIDGES],
        "value_only": [{"ridge": r} for r in RIDGES],
        "predictions": [{"ridge": r} for r in RIDGES],
        "nearest": [{"neighbours": k} for k in (1, 2, 3, 4, 6, 9)],
        "weight_average": [{"share": s} for s in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)],
        "fedavg": [{"rounds": r, "sweeps": s} for r in (10, 30, 60) for s in (5, 20)],
    }


def trial(name: str, option: dict, chosen: dict, scenarios: tuple[str, ...]) -> tuple[float, float]:
    """Mean regret, and the share of quotes that other brains accepted."""
    lives = [live(build_society(s, c), ARMS[name], {**chosen, name: option})
             for s in TUNING for c in scenarios]
    regret = float(np.mean([life.regret for life in lives]))
    judged = sum(life.quotes_judged for life in lives)
    accepted = sum(life.quotes_accepted for life in lives) / max(judged, 1)
    print(f"{name} {option}: regret {regret:.4f} "
          f"lifespan {np.mean([life.lifespan for life in lives]):.1f} "
          f"caught {np.mean([life.banned_guilty for life in lives]):.2f} "
          f"accepted {accepted:.2f} of {judged}", flush=True)
    return regret, accepted


def main() -> None:
    chosen = copy.deepcopy(SETTINGS)
    rings = ("ring3", "ring5")
    for name, options in configurations().items():
        scenarios = rings if name in ("farkas", "robust") else ("honest",)
        regrets = [trial(name, option, chosen, scenarios)[0] for option in options]
        chosen[name] = options[int(np.argmin(regrets))]
        print(f"  -> {name}: {chosen[name]}", flush=True)

    quoting = [{**chosen["farkas"], "ripe": ripe, "margin": margin}
               for ripe in (1.5, 2.9) for margin in (1.3, 1.6)]
    accepted = [trial("farkas", option, chosen, rings)[1] for option in quoting]
    print(f"  -> farkas: {quoting[int(np.argmax(accepted))]}", flush=True)
    more = []
    for ridge, scale in ((0.005, 0.02), (0.005, 0.05), (0.02, 0.02), (0.1, 0.02)):
        more.append({"ridge": ridge, "scale": scale, "threshold": alarm_of(ridge)})
    pool = [chosen["robust"], *more]
    regrets = [trial("robust", option, chosen, rings)[0] for option in pool]
    print(f"  -> robust: {pool[int(np.argmin(regrets))]}", flush=True)


if __name__ == "__main__":
    main()
