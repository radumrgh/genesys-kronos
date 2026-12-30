import json

import pytest

from kronos_lab.core import (
    Claim,
    Experiment,
    NotFrozenError,
    freeze,
    judge,
    run_experiment,
)

BETTER = Claim("mechanism helps", "score", "full", "control", min_gain=0.5)
RARE = Claim("few false alarms", "alarms", "full", None, min_gain=0.1, higher_is_better=False)


def fake_run(arm, seed, scale):
    noise = (seed % 5) * 0.01
    return {"score": {"full": 2.0, "weak": 1.2, "control": 1.0}[arm] + noise, "alarms": 0.0}


def make(claims=(BETTER,), run=fake_run):
    return Experiment(
        key="fake", title="Fake", question="Does it?", arms=("full", "weak", "control"),
        claims=claims, run=run, full_seeds=5,
    )


def test_clear_gain_is_supported():
    assert judge(BETTER, {"full": [2.0, 2.1, 2.0], "control": [1.0, 1.1, 1.0]}).status == "supported"


def test_gain_below_the_threshold_is_refuted_even_when_it_is_positive():
    verdict = judge(BETTER, {"full": [1.2, 1.21, 1.2], "control": [1.0, 1.0, 1.0]})
    assert verdict.status == "refuted"
    assert verdict.gain == pytest.approx(0.2033, abs=1e-3)


def test_noisy_gain_is_undecided():
    assert judge(BETTER, {"full": [0.0, 3.0, 1.9], "control": [1.0, 1.0, 1.0]}).status == "undecided"


def test_one_seed_can_never_settle_a_claim():
    assert judge(BETTER, {"full": [9.0], "control": [0.0]}).status == "undecided"


def test_lower_is_better_flips_the_sign():
    claim = Claim("fewer deaths", "deaths", "full", "control", 10, higher_is_better=False)
    assert judge(claim, {"full": [60, 61, 62], "control": [140, 141, 142]}).status == "supported"
    assert judge(claim, {"full": [140, 141, 142], "control": [60, 61, 62]}).status == "refuted"


def test_absolute_bound_without_an_opponent():
    assert judge(RARE, {"full": [0.0, 0.0, 0.0]}).status == "supported"
    assert judge(RARE, {"full": [0.5, 0.5, 0.5]}).status == "refuted"


def test_full_run_needs_frozen_claims(tmp_path):
    with pytest.raises(NotFrozenError):
        run_experiment(make(), scale="full", folder=tmp_path)
    freeze(make(), tmp_path)
    assert run_experiment(make(), scale="full", folder=tmp_path)["verdict"] == "survived"


def test_moving_a_threshold_after_freezing_is_caught(tmp_path):
    freeze(make(), tmp_path)
    moved = Claim("mechanism helps", "score", "full", "control", min_gain=0.1)
    with pytest.raises(NotFrozenError, match="changed"):
        run_experiment(make((moved,)), scale="full", folder=tmp_path)
    with pytest.raises(FileExistsError):
        freeze(make((moved,)), tmp_path)


def test_full_run_never_touches_tuning_seeds(tmp_path):
    seen = []

    def spy(arm, seed, scale):
        seen.append(seed)
        return fake_run(arm, seed, scale)

    freeze(make(run=spy), tmp_path)
    run_experiment(make(run=spy), scale="full", folder=tmp_path)
    assert min(seen) >= 1000


def test_one_refuted_claim_kills_the_idea(tmp_path):
    never = Claim("impossible", "score", "full", "control", min_gain=50)
    experiment = make((BETTER, never))
    freeze(experiment, tmp_path)
    report = run_experiment(experiment, scale="full", folder=tmp_path)
    assert report["verdict"] == "killed"
    saved = json.loads((tmp_path / "result.json").read_text())
    assert [c["status"] for c in saved["claims"]] == ["supported", "refuted"]


def test_nan_is_an_error_not_a_result(tmp_path):
    broken = make(run=lambda arm, seed, scale: {"score": float("nan")})
    with pytest.raises(ValueError, match="score"):
        run_experiment(broken, scale="smoke", folder=tmp_path)


def test_claims_must_name_real_arms():
    with pytest.raises(ValueError, match="nobody"):
        make((Claim("x", "score", "full", "nobody", 0.1),))
