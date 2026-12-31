"""Measuring, saving, going on, and the command line."""

import importlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kronos_world import __main__ as cli
from kronos_world import checkpoint
from kronos_world.gates import gates, judge, run_many
from kronos_world.minds import Arm
from kronos_world.run import ARMS, Interval, ResumeError, Run, interval, run
from tests.world.minds_for_tests import Heir

ROOT = Path(__file__).resolve().parents[2]
HEIR = Arm("heir", Heir)
SHORT = {"ticks": 600, "warmup": 200}


def in_another_process(code: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


# The nets learn at tick 400, so the first half ends with and the second goes on with them.
@pytest.mark.parametrize(
    "arm, half", [("both", 300), ("imitator", 300), ("copy_rich", 300), ("told_pooled", 130),
                  ("net2", 450), ("heir", 700)],
)
def test_a_run_goes_on_in_another_process_as_if_never_stopped(arm, half, tmp_path):
    whole = Run(HEIR if arm == "heir" else arm, 3).advance(half)
    file = tmp_path / "run"
    whole.save(file)
    whole.advance(half)
    given = "HEIR" if arm == "heir" else "None"
    code = f"""
from kronos_world.run import Run
from tests.world.test_run import HEIR
print(Run.resume({str(file)!r}, {given}).advance({half}).fingerprint())"""
    assert in_another_process(code) == whole.fingerprint()


def test_the_same_seed_gives_the_same_fingerprint_in_another_process():
    code = "from kronos_world.run import run; print(run('both', 3, ticks=600, warmup=200)"
    assert in_another_process(code + "['fingerprint'])") == run("both", 3, **SHORT)["fingerprint"]


def test_the_fingerprint_sees_a_change_in_the_last_digit():
    going = Run("rule", 3).advance(50)
    before = going.fingerprint()
    going.valley.pit_condition[2, 1] = np.nextafter(going.valley.pit_condition[2, 1], 9)
    assert going.fingerprint() != before


def test_saving_does_not_disturb_the_run(tmp_path):
    saved, left_alone = Run("net", 3).advance(410), Run("net", 3).advance(410)
    saved.save(tmp_path / "run")
    assert saved.advance(50).fingerprint() == left_alone.advance(50).fingerprint()


def test_two_villages_with_nets_can_live_side_by_side():
    first, second = Run("net", 3), Run("net", 4)
    for _ in range(9):
        first.advance(50)
        second.advance(50)
    assert first.fingerprint() == Run("net", 3).advance(450).fingerprint()


def test_after_loading_the_eyes_show_the_loaded_valley(tmp_path):
    Run("watch", 3).advance(100).save(tmp_path / "run")
    going = Run.resume(tmp_path / "run")
    going.valley.energy[4] = 1.25
    assert going.mind.eyes[4].my_energy == 1.25


class Intruder:
    def __reduce__(self):
        return print, ("this must never run",)


def test_only_known_classes_are_loaded(capsys):
    for thing in (Intruder(), Path("x"), subprocess.Popen):
        with pytest.raises(pickle.UnpicklingError, match="not part of a valley"):
            checkpoint.load(pickle.dumps(thing))
    assert capsys.readouterr().out == ""


def test_a_save_is_refused_for_another_arm_or_after_a_change_of_code(tmp_path, monkeypatch):
    file = tmp_path / "run"
    Run("rule", 3).advance(5).save(file)
    with pytest.raises(ResumeError, match="this is a run of 'rule'"):
        Run.resume(file, ARMS["watch"])
    monkeypatch.setattr(checkpoint, "code_version", lambda *classes: "newer")
    with pytest.raises(ResumeError, match="code has changed"):
        Run.resume(file)
    monkeypatch.undo()
    Run(HEIR, 3).advance(5).save(file)
    with pytest.raises(ResumeError, match="give the arm"):
        Run.resume(file)


def test_measures_are_shares_and_agree_with_each_other():
    result = run("watch", 5, ticks=2000, warmup=500)
    assert 0 < result["waste"] < 1 and 0 <= result["hunger_deaths"] <= 1
    # The table by age leaves out who ate and died of age in the same tick.
    by_age = np.sum(result["age_food"])
    assert by_age <= result["food"] * 50 * 1500 < 1.01 * by_age
    assert result["population"] * 1500 == pytest.approx(np.sum(result["age_ticks"]))
    assert np.isnan(result["opening"])  # no pit opened late enough
    with pytest.raises(ValueError):
        run("rule", 5, ticks=100, warmup=100)


def test_the_opening_score_counts_only_pits_opened_late():
    going = Run("oracle", 5).advance(4500)
    opening, later, pits = going.record.opening(going.valley)
    new = [p for p, rates in going.record.pit_rates.items()
           if p >= going.record.pits_before and len(rates) == 1200]
    assert pits == len(new) > 0
    # The oracle against itself: 1, up to the luck of 100 pots and of each pit's batches.
    assert opening == pytest.approx(1, abs=0.05) and later == pytest.approx(1, abs=0.05)


def test_the_result_says_how_many_new_pits_the_opening_score_leaves_out():
    going = Run("oracle", 5).advance(4500)
    result = going.result()
    assert result["new_pits"] == going.valley.pits_opened - going.record.pits_before
    assert 0 < result["opening_pits"] < result["opening_any_pits"] <= result["new_pits"]
    rates = [r for p, r in going.record.pit_rates.items()
             if p >= going.record.pits_before and len(r) >= 100]
    assert result["opening_any_pits"] == len(rates)
    assert result["opening_any"] == pytest.approx(1, abs=0.05)
    assert Run("rule", 5, warmup=10).advance(50).result()["new_pits"] == 0


def test_what_was_not_measured_is_null_in_files_and_nan_in_python(capsys, tmp_path):
    def refuse(constant):
        raise AssertionError(f"{constant} is not JSON")

    store = tmp_path / "runs"
    for _ in range(2):  # the second time from the file
        results = run_many(["rule"], [3], store=store, **SHORT)
        assert np.isnan(results["rule"][3]["opening"])
    assert json.loads(store.read_text(), parse_constant=refuse)["opening"] is None
    cli.main(["run", "rule", "--ticks", "60", "--warmup", "20", "--no-score"])
    assert json.loads(capsys.readouterr().out, parse_constant=refuse)["opening"] is None


def test_one_seed_gives_no_verdict():
    assert judge(interval([0.9]), 0.15) == judge(interval([]), 0.15) == "too few seeds"
    results = run_many(["random", "oracle", "rule"], [3], **SHORT)
    assert {g.key: g.verdict for g in gates(results)}["G1"] == "too few seeds"


def test_the_interval_is_the_t_interval():
    found = interval([1.0, 2.0, 3.0, 4.0])
    assert found.mean == 2.5
    assert found.high - found.mean == pytest.approx(3.182446 * np.std([1, 2, 3, 4], ddof=1) / 2)
    assert interval([1.0]).low == -np.inf


@pytest.mark.parametrize(
    "values, line, at_most, verdict",
    [
        ((0.2, 0.16, 0.24), 0.15, False, "pass (firm)"),
        ((0.2, 0.1, 0.3), 0.15, False, "pass"),
        ((0.1, 0.0, 0.2), 0.15, False, "FAIL"),
        ((0.1, 0.0, 0.14), 0.15, False, "FAIL (firm)"),
        ((0.7, 0.6, 0.79), 0.8, True, "pass (firm)"),
        ((0.79, 0.7, 0.88), 0.8, True, "pass"),
        ((0.9, 0.85, 0.95), 0.8, True, "FAIL (firm)"),
    ],
)
def test_the_mean_decides_and_the_interval_says_how_firmly(values, line, at_most, verdict):
    assert judge(Interval(*values, 9), line, at_most) == verdict


def test_finished_runs_are_kept_and_reused(tmp_path):
    store, told = tmp_path / "runs.jsonl", []
    arms = ["random", "oracle", "rule", HEIR]
    first = run_many(arms, [3, 4], store=store, workers=2, tell=told.append, **SHORT)
    assert len(told) == len(store.read_text().splitlines()) == 8
    again = run_many(arms, [3, 4], store=store, tell=told.append, **SHORT)
    assert len(told) == 8
    for arm, by_seed in first.items():
        for seed, result in by_seed.items():
            assert again[arm][seed]["fingerprint"] == result["fingerprint"]
    run_many(["rule"], [3], store=store, tell=told.append, ticks=700, warmup=200)
    assert len(told) == 9  # another length is another run


def test_a_retuned_mind_does_not_get_its_old_runs_back(tmp_path):
    store, told = tmp_path / "runs.jsonl", []
    for chance in (0.0, 0.4, 0.4):
        arm = Arm("mine", Heir, {"watch_chance": chance})
        run_many([arm], [3], store=store, tell=told.append, **SHORT)
    assert len(told) == 2


def test_the_code_version_covers_the_parents_of_a_mind(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "parent_mind.py").write_text(
        "from kronos_world.minds import PersonalMind\nclass Parent(PersonalMind): x = 1\n"
    )
    (tmp_path / "child_mind.py").write_text(
        "from parent_mind import Parent\nclass Child(Parent): pass\n"
    )
    child = importlib.import_module("child_mind").Child
    before = checkpoint.code_version(child)
    (tmp_path / "parent_mind.py").write_text("changed")
    assert checkpoint.code_version(child) != before


def test_gates_say_what_was_not_measured():
    results = run_many(["random", "oracle", "rule"], [3, 4], **SHORT)
    verdicts = {gate.key: gate.verdict for gate in gates(results)}
    assert verdicts["G2"] == verdicts["G3"] == verdicts["G4"] == "not measured"
    assert verdicts["G1"].startswith("pass") and verdicts["G8"] == "pass"


def test_seeds_on_the_command_line():
    assert cli.seeds("6000-6002,9") == [6000, 6001, 6002, 9]
    for wrong in ("", "a", "3-1", "4,4"):
        with pytest.raises(Exception, match="seed"):
            cli.seeds(wrong)


def test_the_commands_run(capsys, tmp_path):
    cli.main(["list"])
    listed = capsys.readouterr().out
    assert all(f"| {name} |" in listed for name in ARMS)
    assert "one free, perfect memory for the whole village" in listed

    short = ["--ticks", "300", "--warmup", "100"]
    cli.main(["run", "rule", "--seed", "3", "--save", str(tmp_path / "r"), *short])
    first = json.loads(capsys.readouterr().out)
    assert first["ticks"] == 300 and "score" in first
    longer = ["--ticks", "500", "--warmup", "100", "--no-score"]
    cli.main(["run", "rule", "--seed", "3", "--resume", str(tmp_path / "r"), *longer])
    resumed = json.loads(capsys.readouterr().out)
    cli.main(["run", "rule", "--seed", "3", *longer])
    assert json.loads(capsys.readouterr().out)["fingerprint"] == resumed["fingerprint"]

    mine = "tests.world.minds_for_tests:Heir"
    cli.main(["compare", mine, "copy_rich", "--seeds", "3-4", *short])
    out = capsys.readouterr().out
    assert "| Heir - watch_few |" in out and "net2, was not run" in out
    assert "sees the richest person's pot exactly" in out


def test_going_on_takes_seed_and_warm_up_from_the_file(capsys, tmp_path):
    file = str(tmp_path / "r")
    cli.main(["run", "rule", "--seed", "3", "--ticks", "60", "--warmup", "20", "--save", file])
    cli.main(["run", "rule", "--resume", file, "--ticks", "80", "--no-score"])
    assert '"warmup": 20' in capsys.readouterr().out
    with pytest.raises(SystemExit, match="holds seed 3"):
        cli.main(["run", "rule", "--resume", file, "--seed", "4", "--ticks", "80"])
