"""Settings of every arm, written by hand from the output of tune.py."""

SETTINGS = {
    "farkas": {"radius": 3.5, "own_ratio": None, "check": "residual"},
    "robust": {"ridge": 0.02, "scale": 0.1, "threshold": 0.15},
    "solo": {"ridge": None},
    "value_only": {"ridge": None},
    "predictions": {"ridge": 0.05, "scale": float("inf")},
    "nearest": {"neighbours": 2},
    "weight_average": {"share": 0.5},
    "fedavg": {"rounds": 30, "sweeps": 5},
}
