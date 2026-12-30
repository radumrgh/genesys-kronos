"""Tuning, on seeds below 1000 only: python -m kronos_lab.experiments.farkas.tune

Every tunable arm gets six configurations on the same twelve villages. Alarm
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


def configurations() -> dict[str, list[dict]]:
    size = calibrated(ARMS["no_proof"], SETTINGS, {
        "radius": lambda m: float(np.sqrt(2 * m.tension)),
        "ratio": lambda m: float(np.sqrt(2 * m.tension)) / m.own_need(),
    })
    farkas = [
        {"radius": size["radius"], "own_ratio": own, "check": check}
        for own in (None, size["ratio"]) for check in ("residual", "quote", "multiplier")
    ]
    robust = []
    for ridge in (0.02, 0.1):
        trial = {**SETTINGS, "robust": {"ridge": ridge, "scale": INF, "threshold": INF}}
        alarm = calibrated(ARMS["robust"], trial, {"alarm": lambda m: m.alarm})["alarm"]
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


def main() -> None:
    chosen = copy.deepcopy(SETTINGS)
    for name, options in configurations().items():
        scenarios = ("ring3", "ring5") if name in ("farkas", "robust") else ("honest",)
        scores = []
        for option in options:
            settings = {**chosen, name: option}
            lives = [live(build_society(s, c), ARMS[name], settings)
                     for s in TUNING for c in scenarios]
            scores.append(float(np.mean([life.regret for life in lives])))
            caught = np.mean([life.banned_guilty for life in lives])
            days = np.mean([life.lifespan for life in lives])
            print(f"{name} {option}: regret {scores[-1]:.4f} lifespan {days:.1f} "
                  f"caught {caught:.2f}", flush=True)
        chosen[name] = options[int(np.argmin(scores))]
        print(f"  -> {name}: {chosen[name]}", flush=True)


if __name__ == "__main__":
    main()
