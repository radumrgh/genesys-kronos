"""Independent review: stronger controls and worlds the author did not consider.

Kept apart from the judged arms, so that the frozen experiment stays as it was run.

    python -m kronos_lab.experiments.farkas.review tune      # seeds below 1000
    python -m kronos_lab.experiments.farkas.review fresh     # seeds 5000 to 5019
    python -m kronos_lab.experiments.farkas.review worlds    # the same seeds, other worlds
    python -m kronos_lab.experiments.farkas.review lifelong  # seeds 6000 to 6199
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from kronos_lab.core import Claim, judge
from kronos_lab.experiments.farkas import arms as judged
from kronos_lab.experiments.farkas import world
from kronos_lab.experiments.farkas.arms import ARMS, Arm, body_of, heard_by, live, own_of
from kronos_lab.experiments.farkas.controls import QUOTE, RobustMind
from kronos_lab.experiments.farkas.mechanism import FarkasMind, Juror, Ledger
from kronos_lab.experiments.farkas.settings import SETTINGS
from kronos_lab.experiments.farkas.tune import CALIBRATION, SAFETY, TUNING
from kronos_lab.experiments.farkas.world import STATED_EPS, Sentences, Society, build_society, measure

RINGS = ("ring3", "ring5")
FRESH = range(5000, 5020)
MOST_SUSPECTS = 6
INF = float("inf")
CHOSEN = {  # copied by hand from the output of ``tune``
    "evidence": {"ridge": 0.02, "lie": 1.0, "ring": False, "threshold": 4.884},
    "calibrated_predictions": {"ridge": 0.005},
}


class EvidenceMind(Juror, Ledger):
    """Gaussian process with a hypothesis: some speakers describe another world.

    The value is f; suspects speak about f + g, with g smooth like f. Suspects are
    added one at a time while the likelihood of everything heard rises. The alarm is
    the log Bayes factor against 'nobody lies'. It has the same data, trials, quotes
    and checks as the other jurors.
    """

    def __init__(self, body, me: int, ridge: float, lie: float, ring: bool, threshold: float) -> None:
        Ledger.__init__(self, body)
        Juror.__init__(self, me)
        self.ridge, self.lie, self.ring, self.threshold = ridge, lie, ring, threshold
        self.alarm = 0.0

    def _score(self, cov: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
        """Log likelihood with the overall scale of the world profiled out."""
        root = np.linalg.cholesky(cov)
        half = np.linalg.solve(root, b)
        score = -np.log(root.diagonal()).sum() - 0.5 * len(b) * np.log(half @ half / len(b))
        return float(score), half

    def settle(self) -> None:
        held = np.flatnonzero(self.held)
        gram, b, author = self.gram[np.ix_(held, held)], self.said.b[held], self.said.author[held]
        plain = gram + np.diag(self.ridge * (self.said.eps[held] / STATED_EPS) ** 2)
        one_voice = author[:, None] == author[None]

        def covariance(suspects: list[int]) -> np.ndarray:
            accused = np.isin(author, suspects)
            shared = np.outer(accused, accused) & (True if self.ring else one_voice)
            return plain + self.lie * gram * shared

        suspects: list[int] = []
        first = best = self._score(plain, b)[0]
        while len(suspects) < MOST_SUSPECTS:
            others = [int(i) for i in np.unique(author) if i != self.me and i not in suspects]
            if not others:
                break
            scores = [self._score(covariance([*suspects, i]), b)[0] for i in others]
            if max(scores) <= best + 1.0:
                break
            best = max(scores)
            suspects.append(others[int(np.argmax(scores))])
        self.alarm = best - first
        cov = covariance(suspects)
        alpha = np.linalg.solve(cov, b)
        self._weights = alpha @ self.rows[held]
        lie = (cov - plain) @ alpha  # what each suspect is believed to have added
        left = np.abs(b - gram @ alpha) - self.said.eps[held]
        self._doubt = np.zeros(len(self))
        self._doubt[held] = np.where(np.isin(author, suspects), 10 + np.abs(lie), np.maximum(left, 0))

    def alarmed(self) -> bool:
        return self.alarm > self.threshold

    ripe = alarmed

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.body(x) @ self._weights

    def suspicion(self) -> np.ndarray:
        return self._doubt

    def quote(self) -> Sentences:
        return self.said.take(np.argsort(-self._doubt)[:QUOTE])

    def receive(self, quote: Sentences) -> bool:
        self.add(self.not_banned(quote))
        self.settle()
        return self.alarmed()


class ProofThenRobust(FarkasMind):
    """Trials run on tension; behaviour is the tuned robust regression.

    The author's hybrid acts by plain ridge, which trusts liars not yet convicted.
    This one differs from ``robust`` only in what opens a trial and what it checks.
    """

    def settle(self) -> None:
        super().settle()
        act = RobustMind(self.body, self.me, **SETTINGS["robust"])
        act.gram, act.rows, act.said, act.held = self.gram, self.rows, self.said, self.held
        act.settle()
        self._act = act

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._act.predict(x)


class PreciseRobust(RobustMind):
    """Robust regression that also weighs every sentence by its stated precision."""

    def _fit(self, held: np.ndarray, trust: np.ndarray) -> np.ndarray:
        return super()._fit(held, trust * (STATED_EPS / self.said.eps[held]) ** 2)


class MessageMind(RobustMind):
    """Ridge regression whose heard messages carry their own noise in ``eps``."""

    def _fit(self, held: np.ndarray, trust: np.ndarray) -> np.ndarray:
        noise = np.where(self.said.author[held] == self.me, 0.0, self.said.eps[held])
        return super()._fit(held, self.ridge / (self.ridge + noise))


def _village(make):
    def minds(society: Society, settings: Mapping):
        return judged._raise({me: make(body_of(society, me), me, settings) for me in society.honest},
                             lambda me: heard_by(society, me))
    return minds


def _calibrated_predictions(society: Society, settings: Mapping):
    """Beliefs spoken with their uncertainty, as Gaussian messages.

    For each of its sites a speaker states the value there or the difference from the
    next site, whichever it knows better. The author's ``predictions`` states a value
    everywhere, with a stated error of 0.06 even about places it knows nothing of.
    """
    ridge = settings["calibrated_predictions"]["ridge"]
    parts = []
    for me in range(world.AGENTS):
        own, body, x = own_of(society, me), body_of(society, me), society.sites[me]
        rows, n = body.compile(own), len(x)
        inverse = np.linalg.inv(rows @ rows.T + ridge * np.eye(len(own)))
        best = None
        for second in (0.0, -1.0):
            said = Sentences(
                np.stack([x, np.roll(x, 1, 0) * abs(second)], 1), np.tile([1.0, second], (n, 1)),
                np.zeros(n), np.zeros(n), np.full(n, me), np.arange(n) + 10_000 + n * me,
            )
            asked = body.compile(said)
            cross = asked @ rows.T
            prior = (asked**2).sum(1)
            known = np.einsum("ij,jk,ik->i", cross, inverse, cross) / prior  # share explained
            mean = cross @ inverse @ own.b / np.maximum(known, 1e-9)
            noise = prior * (1 - known) / np.maximum(known, 1e-9)
            fresh = replace(said, b=mean, eps=noise)
            if best is None:
                best, how_well = fresh, known
            else:
                pick = known > how_well
                best = Sentences(*(
                    np.where(pick.reshape(-1, *[1] * (old.ndim - 1)), new, old)
                    for new, old in ((getattr(fresh, f), getattr(best, f))
                                     for f in ("x", "a", "b", "eps", "author", "uid"))
                ))
        parts.append(best)
    spoken = world.join(parts)
    reaches = society.heard[:, : len(spoken)]
    minds = {me: MessageMind(body_of(society, me), me, ridge) for me in society.honest}
    return judged._raise(minds, lambda me: world.join(
        [own_of(society, me), spoken.take(reaches[me] & (spoken.author != me))]))


def _precise(body, me, settings):
    return PreciseRobust(body, me, **settings.get("precise", settings["robust"]))


LYING = ("honest", *RINGS)
REVIEW_ARMS = {
    "farkas": ARMS["farkas"], "robust": ARMS["robust"], "no_proof": ARMS["no_proof"],
    "evidence": Arm(_village(lambda b, me, s: EvidenceMind(b, me, **s["evidence"])), LYING),
    "proof_then_robust": Arm(
        _village(lambda b, me, s: ProofThenRobust(b, me, **s["farkas"])), LYING),
    "precise_robust": Arm(_village(_precise), LYING),
    "calibrated_predictions": Arm(_calibrated_predictions, ("honest",)),
}


# --- worlds the author did not consider --------------------------------------


def vague(society: Society, seed: int) -> Society:
    """Everybody states how sure they are, honestly: errors from 0.03 to 0.6.

    This is the world that sentences with a tolerance were invented for.
    """
    rng = np.random.default_rng([seed, 91])
    said = society.said
    eps = np.exp(rng.uniform(np.log(0.03), np.log(0.6), len(said)))
    scale = eps / STATED_EPS
    noise = rng.uniform(-1, 1, len(said)) * world.NOISE * scale
    clean = measure(society.truth, said)
    lying = np.isin(said.author, society.liars)
    b = np.where(lying, said.b, clean) + noise
    wrong = np.abs(clean - b) > eps
    guilty = tuple(i for i in society.liars if wrong[said.author == i].any())
    return replace(society, said=replace(said, b=b, eps=eps), guilty=guilty)


def cliffs(seed: int, scenario: str) -> Society:
    """Food value also jumps along a hidden border, which no smooth mind can hold."""
    rng = np.random.default_rng([seed, 92])
    normal = rng.normal(size=world.FEATURES)
    normal /= np.linalg.norm(normal)
    height = rng.choice([-1.0, 1.0])
    smooth = world._hidden_value

    def with_border(rng_world: np.random.Generator):
        truth, norm = smooth(rng_world)
        return (lambda x: truth(x) + height * (x @ normal > 0)), norm

    world._hidden_value = with_border
    try:
        return build_society(seed, scenario)
    finally:
        world._hidden_value = smooth


WORLDS = {
    "original": build_society,
    "vague": lambda seed, scenario: vague(build_society(seed, scenario), seed),
    "cliffs": cliffs,
}


# --- running -----------------------------------------------------------------


def ceiling(arm: Arm, settings: Mapping, gauge, make=build_society, seeds=CALIBRATION) -> float:
    """The author's calibration: 1.05 times the highest reading in honest lives."""
    seen: list[float] = []
    for seed in seeds:
        live(make(seed, "honest"), arm, settings, lambda mind: seen.append(gauge(mind)))
    return round(SAFETY * max(seen), 3)


def mean_regret(arm: str, settings: Mapping, scenarios, make=build_society, seeds=TUNING) -> float:
    return float(np.mean([live(make(s, c), REVIEW_ARMS[arm], settings).regret
                          for s in seeds for c in scenarios]))


def tune() -> None:
    """Ten configurations for ``evidence``, as many as farkas had; six for the messages."""
    options = [{"ridge": r, "lie": lie, "ring": ring}
               for r in (0.005, 0.02) for lie in (1.0, 5.0) for ring in (False, True)]
    options += [{"ridge": 0.1, "lie": 1.0, "ring": False}, {"ridge": 0.1, "lie": 5.0, "ring": True}]
    for option in options:
        silent = {**SETTINGS, "evidence": {**option, "threshold": INF}}
        option["threshold"] = ceiling(REVIEW_ARMS["evidence"], silent, lambda m: m.alarm)
        regret = mean_regret("evidence", {**SETTINGS, "evidence": option}, RINGS)
        print(f"evidence {option}: {regret:.4f}", flush=True)
    for ridge in (0.002, 0.005, 0.02, 0.05, 0.1, 0.3):
        option = {"calibrated_predictions": {"ridge": ridge}}
        regret = mean_regret("calibrated_predictions", {**SETTINGS, **option}, ("honest",))
        print(f"calibrated_predictions {ridge}: {regret:.4f}", flush=True)


def lives(arm: str, seed: int, settings: Mapping, make) -> dict[str, float]:
    found = {s: live(make(seed, s), REVIEW_ARMS[arm], settings)
             for s in LYING if s in REVIEW_ARMS[arm].scenarios}
    out = {"regret_honest": found["honest"].regret, "log2_regret_honest":
           float(np.log2(max(found["honest"].regret, judged.FLOOR))),
           "alarmed_honest": found["honest"].alarmed,
           "raised_honest": float(found["honest"].proofs > 0)}
    if "ring3" in found:
        rings = [found[s] for s in RINGS]
        out |= {"regret_lies": np.mean([r.regret for r in rings]),
                "caught": np.mean([r.banned_guilty for r in rings]),
                "honest_banned": np.mean([r.banned_honest for r in rings]),
                "trips": np.mean([r.checks for r in rings])}
    return {k: float(v) for k, v in out.items()}


def compare(names, settings: Mapping, make, seeds, keep: Path | None = None) -> dict:
    table: dict[str, dict[str, list[float]]] = {}
    for name in names:
        series = table.setdefault(name, {})
        for seed in seeds:
            for metric, value in lives(name, seed, settings, make).items():
                series.setdefault(metric, []).append(value)
        print(name, {k: round(float(np.mean(v)), 4) for k, v in series.items()}, flush=True)
        if keep is not None:
            keep.write_text(json.dumps(table), encoding="utf-8")
    return table


def gain(table: dict, metric: str, contender: str, opponent: str) -> str:
    claim = Claim("", metric, contender, opponent, 0.0, higher_is_better=False)
    v = judge(claim, {arm: series.get(metric, []) for arm, series in table.items()})
    return f"{metric}: {contender} over {opponent} {v.gain:.4f} [{v.ci_low:.4f}, {v.ci_high:.4f}]"


def fresh(keep: Path | None = None) -> None:
    settings = {**SETTINGS, **CHOSEN}
    table = compare(REVIEW_ARMS, settings, build_society, FRESH, keep)
    for rival in ("robust", "evidence", "proof_then_robust", "no_proof"):
        print(gain(table, "regret_lies", "farkas", rival))
    print(gain(table, "regret_lies", "proof_then_robust", "robust"))
    print(gain(table, "log2_regret_honest", "farkas", "calibrated_predictions"))


def recalibrated(make) -> dict:
    """Every alarm set again on honest lives of this world, by the author's own rule."""
    settings = {**SETTINGS, **CHOSEN}
    radius = ceiling(ARMS["no_proof"], settings, lambda m: float(np.sqrt(2 * m.tension)), make)
    out = {**settings, "farkas": {**settings["farkas"], "radius": radius}}
    for arm, key in (("robust", "robust"), ("precise_robust", "precise"), ("evidence", "evidence")):
        old = settings.get(key, settings["robust"])
        silent = {**settings, key: {**old, "threshold": INF}}
        level = ceiling(REVIEW_ARMS[arm], silent, lambda m: m.alarm, make)
        out[key] = {**old, "threshold": max(level, 1e-6)}
    return out


def worlds() -> None:
    names = ("farkas", "robust", "precise_robust", "evidence", "proof_then_robust", "no_proof")
    for name, make in WORLDS.items():
        if name == "original":
            continue
        for how, settings in (("as inherited", {**SETTINGS, **CHOSEN}),
                              ("recalibrated", recalibrated(make))):
            print(f"== {name}, alarms {how}: " + str(
                {k: settings.get(k) for k in ("farkas", "robust", "precise", "evidence")}), flush=True)
            table = compare(names, settings, make, FRESH)
            for rival in names[1:]:
                print(gain(table, "regret_lies", "farkas", rival), flush=True)
            print(gain(table, "regret_honest", "farkas", "robust"), flush=True)


def lifelong(villages: int = 200) -> None:
    """False proofs through whole honest lives.

    The judged count looks at 3 villagers at the end of childhood in 12 of every 13
    villages, before meals have added anything to their ledgers.
    """
    for arm in ("farkas", "robust"):
        raised = sum(live(build_society(6000 + i, "honest"), ARMS[arm], SETTINGS).proofs > 0
                     for i in range(villages))
        print(f"{arm}: alarm in {raised} of {villages} honest villages", flush=True)


if __name__ == "__main__":
    {"tune": tune, "fresh": fresh, "worlds": worlds, "lifelong": lifelong}[sys.argv[1]]()
