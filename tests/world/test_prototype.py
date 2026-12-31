"""The package gives the same village as the frozen prototype, to the last digit."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kronos_world.run import ARMS, Run, run

PROTOTYPE = Path(__file__).resolve().parents[2] / "docs" / "world" / "prototype"
SEEDS = (6000, 6001, 6002)
# The prototype has no watcher with fewer trials.
PORTED = [name for name in ARMS if name != "watch_few"]
SHORT = {"ticks": 600, "warmup": 200}  # by then the nets have learned and been used
FIELDS = {
    "food": "food",
    "early": "early_food",
    "pop": "population",
    "births": "children",
    "deaths": "deaths",
    "pots": "pots",
    "pits": "pits",
}

# Runs the prototype itself, so that the comparison also holds on a computer whose
# arithmetic differs in the last digit from the one that made the recorded runs.
SCRIPT = """
import json, sys
import numpy as np
import agents
from arms import *
z = np.load(HERE + "/instinct.npz")
agents._I = (z["grid"], z["rec"], z["y"])
agents.TAG = "base_"
out = {}
for name in sys.argv[3:]:
    kind, settings = ARMS[name]
    out[name] = run(lambda w, s: kind(w, s, **dict(settings)), 6000,
                    c=Cfg(**STAGE["base"]), T=int(sys.argv[1]), burn=int(sys.argv[2]))
print(json.dumps(out, default=float))
"""


@pytest.fixture(scope="module")
def prototype(tmp_path_factory):
    folder = tmp_path_factory.mktemp("prototype") / "copy"  # it writes next to itself
    shutil.copytree(PROTOTYPE, folder, ignore=shutil.ignore_patterns("*.jsonl", "__pycache__"))
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(SHORT["ticks"]), str(SHORT["warmup"]), *PORTED],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": str(folder), "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)


def differences(ours, theirs):
    return {
        old: (ours[new], theirs[old]) for old, new in FIELDS.items() if ours[new] != theirs[old]
    }


@pytest.mark.parametrize("arm", PORTED)
def test_a_short_run_equals_the_prototype(arm, prototype):
    ours = run(arm, 6000, **SHORT)
    assert differences(ours, prototype[arm]) == {}
    assert ours["age_ticks"][0] == prototype[arm]["agesum"][1]


@pytest.fixture(scope="module")
def recorded():
    lines = (PROTOTYPE / "final.jsonl").read_text(encoding="utf-8").splitlines()
    runs = [json.loads(line) for line in lines]
    return {(r["arm"], r["seed"]): r for r in runs if r["stage"] == "base"}


@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("arm", PORTED)
def test_a_full_run_equals_the_recorded_one(arm, seed, recorded):
    ours = Run(arm, seed).advance(10_000).result()
    theirs = recorded[arm, seed]
    assert differences(ours, theirs) == {}
    assert [ours["age_food"][0], ours["age_ticks"][0]] == theirs["agesum"]
    if arm == "hermits":
        assert [ours["age_food"][1], ours["age_ticks"][1]] == theirs["hermit"]
