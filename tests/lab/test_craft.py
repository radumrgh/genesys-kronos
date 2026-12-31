"""Experiments on Craft meet fresh valleys and every rival."""

import importlib
import inspect

import pytest

from kronos_lab import craft
from kronos_lab.__main__ import available
from kronos_lab.core import Claim, Experiment, format_report, run_experiment
from kronos_world.minds import Arm
from kronos_world.rivals import RIVALS, Learner

MINE = Arm("mine", Learner, {"watch_chance": 0.3})
BEATS = Claim("beats watching", "score", "mine", "watch", 0.05)


def make(**changes):
    given = {"key": "try", "title": "Try", "question": "Does it?", "arms": [MINE],
             "claims": [BEATS], **changes}
    return craft.craft_experiment(**given)


def test_the_rivals_are_added_without_being_asked_for():
    experiment = make()
    legal = {name for name, arm in RIVALS.items() if arm.legal}
    assert {"rule", "alone", "imitator", "tablets", "both", "watch"} <= legal
    assert set(experiment.arms) == {"mine", *legal, "copy_rich", "net2"}
    assert craft.missing_rivals(experiment) == []
    assert "net2 breaks the physics: one free, perfect memory" in experiment.question
    assert experiment.full_seeds == 48


def test_a_rival_is_left_out_only_with_a_reason_that_the_report_prints():
    experiment = make(without={"net2": "this is about hunger, not knowledge"})
    assert "net2" not in experiment.arms
    assert "Left out: net2, because this is about hunger" in experiment.question
    assert craft.missing_rivals(experiment) == []
    for wrong in ({"net2": " "}, {"nett": "a slip"}):
        with pytest.raises(ValueError):
            make(without=wrong)


def test_no_arm_can_take_the_name_of_a_rival():
    with pytest.raises(ValueError, match="two arms"):
        make(arms=[Arm("watch", Learner)], claims=[])


def test_forgetting_a_rival_by_hand_is_noticed():
    forgetful = Experiment("x", "X", "Does it?", ("mine", "watch"), (BEATS,), run=lambda *a: {})
    assert "net2" in craft.missing_rivals(forgetful)


def test_every_experiment_on_craft_has_all_rivals():
    for key in available():
        module = importlib.import_module(f"kronos_lab.experiments.{key}")
        folder = [module, *(m for _, m in inspect.getmembers(module, inspect.ismodule))]
        if any("kronos_world" in inspect.getsource(m) or "lab.craft" in inspect.getsource(m)
               for m in folder if m.__name__.startswith("kronos_lab.experiments")):
            assert craft.missing_rivals(module.EXPERIMENT) == [], key


def test_every_experiment_gets_valleys_of_its_own():
    seeds = {craft.valley_seed(key, seed) for key in ("a", "b") for seed in range(1000, 1048)}
    assert len(seeds) == 96
    assert min(seeds) > 11_011  # Craft was tuned and tested on low numbers


def test_a_smoke_run_gives_a_report(tmp_path):
    slow = {"net2": "too slow for this test"}
    report = run_experiment(make(without=slow), "smoke", tmp_path)
    assert report["arms"]["mine"]["score"] != report["arms"]["watch"]["score"]
    text = format_report(report)
    assert "Left out: net2" in text and "hunger_deaths" in text
