"""Settings of every arm, copied by hand from the output of tune.py."""

SETTINGS = {
    "farkas": {"radius": 4.517, "own_ratio": None, "check": "multiplier",
               "ripe": 2.9, "margin": 1.6},
    "robust": {"ridge": 0.1, "scale": 0.02, "threshold": 0.085},
    "plain": {"ridge": 0.02},  # the inventor's value; not tuned; oracle and hybrid use it
    "solo": {"ridge": 0.005},
    "value_only": {"ridge": 0.005},
    "predictions": {"ridge": 0.3},
    "nearest": {"neighbours": 4},
    "weight_average": {"share": 0.0},
    "fedavg": {"rounds": 60, "sweeps": 5},
}
