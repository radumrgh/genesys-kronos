"""Forecasts of what a set of pots teaches, fitted on tuning valleys and then frozen.

    python -m kronos_lab.experiments.price_of_copying.forecast   # tuning.json to forecast.json

Three rivals explain knowledge without looking at what the fitter found:
- coverage: seven things anybody can count (``pots.MEASURES``);
- distinct: one of them, the number of distinct pots;
- information: how much the pots leave open about the food of new recipes (instrument 1b).

Valleys differ in how hard they are. A forecast is about differences between sets of pots
in one valley, so its weights are fitted on departures from each valley's mean.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from kronos_lab.experiments.price_of_copying.pots import MEASURES

RECORD = Path(__file__).parent / "forecast.json"
TUNING = Path(__file__).parent / "tuning.json"
KINDS = ("coverage", "distinct", "information")
# Kept as first written. On valleys left out, 10 explains a little more (0.193 against 0.185),
# but it pulls the forecast towards "no difference" and so would create an unexplained rest.
RIDGE = 1.0
SIZES = ("", "whole_")


def explains(kind: str, arm: Mapping, size: str = "") -> list[float]:
    if kind == "information":
        return [arm[f"{size}doubt_near"], arm[f"{size}doubt_odd"]]
    seen = arm[f"{size}coverage"]
    return [seen[MEASURES.index("distinct pots")]] if kind == "distinct" else list(seen)


def rows(piece: Mapping[str, Mapping], kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Every set of pots of one valley: what explains it, and the knowledge it gave."""
    x, y = [], []
    for name, arm in piece.items():
        for size in SIZES:
            known = f"{size}knowledge" in arm and f"{size}coverage" in arm
            if known and not name.startswith("null"):
                x.append(explains(kind, arm, size))
                y.append(arm[f"{size}knowledge"])
    return np.array(x), np.array(y)


def fit(pieces: Sequence[Mapping], kind: str) -> dict:
    sets = [rows(piece, kind) for piece in pieces]
    x = np.concatenate([a - a.mean(0) for a, _ in sets])
    y = np.concatenate([b - b.mean() for _, b in sets])
    scale = np.maximum(x.std(0), 1e-6)
    z = x / scale
    weights = np.linalg.solve(z.T @ z + RIDGE * np.eye(z.shape[1]), z.T @ y) / scale
    centre = np.concatenate([a for a, _ in sets]).mean(0)
    level = np.concatenate([b for _, b in sets]).mean()
    return {"weights": weights.tolist(), "start": float(level - centre @ weights)}


def predict(rule: Mapping, explained_by: Sequence[float]) -> float:
    return float(rule["start"] + np.dot(rule["weights"], explained_by))


def left_out(pieces: Sequence[Mapping], kind: str) -> dict[str, float]:
    """Error on valleys that the fit did not see, about differences inside a valley."""
    wrong, total = 0.0, 0.0
    for i, piece in enumerate(pieces):
        rule = fit([p for j, p in enumerate(pieces) if j != i], kind)
        x, y = rows(piece, kind)
        guess = x @ np.array(rule["weights"])
        wrong += (((y - y.mean()) - (guess - guess.mean())) ** 2).sum()
        total += ((y - y.mean()) ** 2).sum()
    return {"explained": 1 - wrong / total}


def main() -> None:
    tuning = json.loads(TUNING.read_text("utf-8"))
    record = {"tuning_seeds": tuning["seeds"], "measures": MEASURES, "rules": {}, "left_out": {}}
    for world in ("craft", "garden"):
        known = tuning[world]
        kinds = KINDS if world == "craft" else KINDS[:2]
        record["rules"][world] = {kind: fit(known, kind) for kind in kinds}
        record["left_out"][world] = {kind: left_out(known, kind) for kind in kinds}
    RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record["left_out"], indent=1))


if __name__ == "__main__":
    main()
