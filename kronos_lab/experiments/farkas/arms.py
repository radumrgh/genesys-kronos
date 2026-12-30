"""The arms, the life every arm lives, and the metrics of a run."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from kronos_lab.experiments.farkas.controls import (
    NearestRule,
    ProofThenRidge,
    RobustMind,
    averaged_weights,
    federated_weights,
    spoken_predictions,
)
from kronos_lab.experiments.farkas.mechanism import Body, FarkasMind
from kronos_lab.experiments.farkas.settings import SETTINGS
from kronos_lab.experiments.farkas.world import (
    DAYS,
    STATED_EPS,
    Sentences,
    Society,
    build_society,
    join,
    measure,
)

BLOCK = 5  # days between two evenings of thinking
CHECKS = 4  # trips a villager can make per block
TRIP = 0.1  # energy, in days of living
MEAL = 1.2  # energy of the best meal on offer; a random meal gives nothing
START, FULL = 4.0, 12.0
FLOOR = 1e-3  # regrets below this count as equal when compared as ratios
SMALLEST_LIE = 0.05  # below the noise of a single honest sentence
SAMPLED = 3  # listeners per extra honest village in the false-proof count
QUIET_TALK = {"quiet_lie_sparse": 3, "quiet_lie_dense": 50}

Minds = dict[int, object]


@dataclass(frozen=True)
class Arm:
    """``minds`` builds the honest villagers as they are when childhood ends."""

    minds: Callable[[Society, Mapping], Minds]
    scenarios: tuple[str, ...]
    quotes: bool = True


@dataclass
class Life:
    regret: float = 0.0
    lifespan: float = 0.0
    proofs: int = 0  # villagers who ever raised the alarm
    alarmed: float = 0.0  # the same, as a share of the honest
    checks: int = 0
    quotes_judged: int = 0
    quotes_accepted: int = 0
    quote_sizes: list[int] = field(default_factory=list)
    banned_guilty: float = 0.0
    banned_honest: float = 0.0


def body_of(society: Society, me: int) -> Body:
    return Body(np.random.default_rng(society.body_seeds[me]), int(society.widths[me]))


def heard_by(society: Society, me: int) -> Sentences:
    return society.said.take(society.heard[me])


def own_of(society: Society, me: int) -> Sentences:
    return society.said.take(society.said.author == me)


def _raise(minds: Minds, said: Callable[[int], Sentences]) -> Minds:
    for me, mind in minds.items():
        mind.add(said(me))
        mind.settle()
    return minds


def _learner(society: Society, me: int, settings: Mapping):
    """A mind without proofs: the hearing rule, or ridge regression if tuned so."""
    if settings["ridge"] is None:
        return FarkasMind(body_of(society, me), me)
    return RobustMind(body_of(society, me), me, **settings)


def _solo(society: Society, settings: Mapping) -> Minds:
    minds = {me: _learner(society, me, settings["solo"]) for me in society.honest}
    return _raise(minds, lambda me: own_of(society, me))


def _farkas(**changes) -> Callable[[Society, Mapping], Minds]:
    def minds(society: Society, settings: Mapping) -> Minds:
        options = {**settings["farkas"], **changes}
        village = {me: FarkasMind(body_of(society, me), me, **options) for me in society.honest}
        return _raise(village, lambda me: heard_by(society, me))

    return minds


def _told_radius(society: Society, settings: Mapping) -> Minds:
    return _farkas(radius=1.15 * society.norm, own_ratio=None)(society, settings)


def _regression(**changes) -> Callable[[Society, Mapping], Minds]:
    def minds(society: Society, settings: Mapping) -> Minds:
        options = {**settings["robust"], **changes}
        village = {me: RobustMind(body_of(society, me), me, **options) for me in society.honest}
        return _raise(village, lambda me: heard_by(society, me))

    return minds


def _oracle(society: Society, settings: Mapping) -> Minds:
    """Told exactly which sentences are false; everything else is kept."""
    def true_talk(me: int) -> Sentences:
        said = heard_by(society, me)
        return said.take(np.abs(measure(society.truth, said) - said.b) <= said.eps)

    village = {me: RobustMind(body_of(society, me), me, **settings["plain"]) for me in society.honest}
    return _raise(village, true_talk)


def _proof_then_ridge(society: Society, settings: Mapping) -> Minds:
    options = {**settings["farkas"], **settings["plain"]}
    village = {me: ProofThenRidge(body_of(society, me), me, **options) for me in society.honest}
    return _raise(village, lambda me: heard_by(society, me))


def _value_only(society: Society, settings: Mapping) -> Minds:
    def values(me: int) -> Sentences:
        said = heard_by(society, me)
        return said.take((said.author == me) | (said.a[:, 1] == 0))

    minds = {me: _learner(society, me, settings["value_only"]) for me in society.honest}
    return _raise(minds, values)


def _predictions(society: Society, settings: Mapping) -> Minds:
    spoken = spoken_predictions(society, _solo(society, settings))
    reaches = society.heard[:, : len(spoken)]

    def beliefs(me: int) -> Sentences:
        return join([own_of(society, me), spoken.take(reaches[me] & (spoken.author != me))])

    minds = {me: _learner(society, me, settings["predictions"]) for me in society.honest}
    return _raise(minds, beliefs)


def _nearest(society: Society, settings: Mapping) -> Minds:
    minds = {me: NearestRule(body_of(society, me), **settings["nearest"])
             for me in society.honest}
    return _raise(minds, lambda me: own_of(society, me))


def _weight_average(society: Society, settings: Mapping) -> Minds:
    first = {me: FarkasMind(body_of(society, me), me) for me in society.honest}
    _raise(first, lambda me: own_of(society, me))
    share = settings["weight_average"]["share"]
    minds = {}
    for me, mind in first.items():
        mean = averaged_weights(first, mind.body.width)
        mixed = (1 - share) * mind.weights + share * mean
        minds[me] = FarkasMind(mind.body, me, birth=mixed)
    # Weights were exchanged after childhood: from here only new experience counts.
    return minds


def _fedavg(society: Society, settings: Mapping) -> Minds:
    shared = Body(np.random.default_rng(society.body_seeds[0]), 300)
    own = {me: own_of(society, me) for me in society.honest}
    common = federated_weights(shared, own, **settings["fedavg"])
    return {me: FarkasMind(shared, me, birth=common) for me in society.honest}


LIES = ("ring3", "ring5", "adaptive3", "adaptive5")
EVERYTHING = ("honest", *LIES, "evasive5", "drift", "overconfident")
ARMS: dict[str, Arm] = {
    "farkas": Arm(_farkas(), EVERYTHING),
    "told_radius": Arm(_told_radius, ("honest", "ring3", "ring5")),
    "no_proof": Arm(_farkas(radius=np.inf, own_ratio=None), ("honest", *LIES)),
    "no_quote": Arm(_farkas(), ("ring3", "ring5"), quotes=False),
    "residual_check": Arm(_farkas(check="residual"), ("ring3", "ring5")),
    "random_check": Arm(_farkas(check="random"), ("ring3", "ring5")),
    "proof_then_ridge": Arm(_proof_then_ridge, ("honest", *LIES)),
    "robust": Arm(_regression(), EVERYTHING),
    "reweight_only": Arm(_regression(threshold=np.inf), ("honest", *LIES)),
    "value_only": Arm(_value_only, ("honest",)),
    "predictions": Arm(_predictions, ("honest",)),
    "weight_average": Arm(_weight_average, ("honest",)),
    "fedavg": Arm(_fedavg, ("honest",)),
    "solo": Arm(_solo, ("honest", "ring3", "ring5")),
    "nearest": Arm(_nearest, ("honest",)),
    "oracle": Arm(_oracle, ("honest", "ring3", "ring5")),
    "quiet_lie_sparse": Arm(_solo, ()),
    "quiet_lie_dense": Arm(_solo, ()),
}


def live(
    society: Society, arm: Arm, settings: Mapping, watch: Callable[[object], None] | None = None
) -> Life:
    """One life. Regret keeps counting what the dead would have chosen.

    ``watch`` sees every mind each evening; only calibration uses it.
    """
    minds = arm.minds(society, settings)
    honest = society.honest
    life = Life()
    energy = {me: START for me in honest}
    days_lived = {me: DAYS for me in honest}
    has_quoted: set[int] = set()
    alarmed: set[int] = set()
    trips = {me: 0 for me in honest}
    losses = []
    worth = np.stack([  # [agent, day, choice]
        society.value_on(day)(society.options[:, day].reshape(-1, society.options.shape[-1]))
        .reshape(society.options.shape[0], -1)
        for day in range(DAYS)
    ], axis=1)
    plain, best = worth.mean(), worth.max(2).mean()

    def evening(day: int) -> None:
        alive = [me for me in honest if energy[me] > 0]
        for me in alive:
            mind = minds[me]
            if not mind.alarmed():
                continue
            alarmed.add(me)
            if arm.quotes and me not in has_quoted and mind.ripe():
                has_quoted.add(me)
                quote = mind.quote()
                life.quote_sizes.append(len(quote))
                for other in alive:
                    if other != me:
                        life.quotes_judged += 1
                        life.quotes_accepted += bool(minds[other].receive(quote))
        for me in alive:
            mind = minds[me]
            for _ in range(CHECKS):
                if not mind.alarmed() or energy[me] <= TRIP:
                    break
                index = mind.choose_check()
                if index is None:
                    break
                noise = society.check_noise[me, trips[me]]
                seen = measure(society.value_on(day), mind.said.take(np.array([index])))[0]
                trips[me] += 1
                life.checks += 1
                energy[me] -= TRIP
                mind.record_check(index, seen + noise, STATED_EPS)

    for start in range(0, DAYS, BLOCK):
        if watch is not None:
            for mind in minds.values():
                watch(mind)
        evening(start)
        for me in honest:
            mind = minds[me]
            days = np.arange(start, start + BLOCK)
            sites = society.options[me, days]
            pick = mind.predict(sites.reshape(-1, sites.shape[-1])).reshape(BLOCK, -1).argmax(1)
            eaten = worth[me, days, pick]
            losses.extend(worth[me, days].max(1) - eaten)
            for day, food in zip(days, eaten, strict=True):
                if energy[me] > 0:
                    gain = MEAL * (food - plain) / (best - plain)
                    energy[me] = min(energy[me] + gain - 1.0, FULL)
                    if energy[me] <= 0:
                        days_lived[me] = int(day) + 1
            place = sites[np.arange(BLOCK), pick]
            mind.add(Sentences(
                np.stack([place, 0 * place], 1), np.tile([1.0, 0.0], (BLOCK, 1)),
                eaten + society.meal_noise[me, days], np.full(BLOCK, STATED_EPS),
                np.full(BLOCK, me), np.full(BLOCK, -1),
            ))
            mind.settle()
    for me in honest:
        if energy[me] > 0 and minds[me].alarmed():
            alarmed.add(me)

    life.regret = float(np.mean(losses) / (best - plain))
    life.lifespan = float(np.mean(list(days_lived.values())))
    life.proofs = len(alarmed)
    life.alarmed = len(alarmed) / len(honest)
    banned = {me: getattr(minds[me], "banned", set()) for me in honest}
    if society.guilty:
        life.banned_guilty = float(np.mean(
            [len(b & set(society.guilty)) / len(society.guilty) for b in banned.values()]
        ))
    life.banned_honest = float(np.mean([len(b - set(society.liars)) for b in banned.values()]))
    return life


@dataclass(frozen=True)
class Scale:
    scenarios: tuple[str, ...]
    quiet_rings: tuple[str, ...]
    extra_honest: int  # more honest villages per seed, to see rare false proofs


SCALES = {
    "smoke": Scale(("honest", "ring3"), ("adaptive3",), 2),
    "full": Scale(EVERYTHING, ("adaptive3", "adaptive5"), 12),
}


def quiet_lie(per: int, seed: int, scale: Scale) -> dict[str, float]:
    """How large a lie a rehearsed ring gets past listeners who know the true radius."""
    metrics = {}
    for ring in scale.quiet_rings:
        height = build_society(seed, ring, per=per).lie_height
        metrics[f"log2_quiet_lie_{ring}"] = math.log2(max(height, SMALLEST_LIE))
    metrics["log2_quiet_lie"] = float(np.mean(list(metrics.values())))
    # If honest talk alone came near the bound, a small quiet lie would mean nothing.
    village = build_society(seed, "honest", per=per)
    listener = FarkasMind(body_of(village, 0), 0)
    listener.add(village.said)
    listener.settle()
    metrics["honest_tension_share"] = listener.tension / ((1.15 * village.norm) ** 2 / 2)
    return metrics


def run(name: str, seed: int, scale: str) -> dict[str, float]:
    size = SCALES[scale]
    if name in QUIET_TALK:
        return quiet_lie(QUIET_TALK[name], seed, size)
    arm = ARMS[name]
    rival = SETTINGS["robust"]
    known = {  # what a ring knows about its listeners, whichever arm is living
        "ring_bound": SETTINGS["farkas"]["radius"] ** 2 / 2,
        "alarm": (rival["ridge"], rival["threshold"]),
    }
    lives = {
        scenario: live(build_society(seed, scenario, **known), arm, SETTINGS)
        for scenario in size.scenarios if scenario in arm.scenarios
    }
    metrics: dict[str, float] = {}
    for scenario, life in lives.items():
        metrics[f"regret_{scenario}"] = life.regret
        metrics[f"lifespan_{scenario}"] = life.lifespan
    if "honest" in lives:
        metrics["log2_regret_honest"] = math.log2(max(lives["honest"].regret, FLOOR))
    tried = arm.minds in JURIES
    rings = {s: lives[s] for s in ("ring3", "ring5") if s in lives}
    if rings:
        metrics["regret_lies"] = float(np.mean([r.regret for r in rings.values()]))
        metrics["lifespan_lies"] = float(np.mean([r.lifespan for r in rings.values()]))
    if tried and rings:
        metrics["caught"] = float(np.mean([r.banned_guilty for r in rings.values()]))
        metrics["honest_banned"] = float(np.mean([r.banned_honest for r in rings.values()]))
        metrics["trips"] = float(np.mean([r.checks for r in rings.values()]))
        judged = sum(r.quotes_judged for r in rings.values())
        accepted = sum(r.quotes_accepted for r in rings.values())
        metrics["alarmed_lies"] = float(np.mean([r.alarmed for r in rings.values()]))
        if judged:  # a village without a quote says nothing about how quotes travel
            metrics["quote_accepted"] = accepted / judged
            metrics["quote_size"] = float(np.mean([n for r in rings.values() for n in r.quote_sizes]))
    if tried:
        for scenario in ("adaptive3", "adaptive5", "evasive5", "drift", "overconfident"):
            if scenario in lives:
                metrics[f"alarms_{scenario}"] = lives[scenario].alarmed
                metrics[f"honest_banned_{scenario}"] = lives[scenario].banned_honest
    if name in COUNT_FALSE_PROOFS and "honest" in lives:
        raised = [lives["honest"].proofs > 0]
        for extra in range(size.extra_honest):
            society = build_society(10_000 * seed + extra + 1, "honest")
            minds = arm.minds(society.of_listeners(SAMPLED), SETTINGS)
            raised.append(any(mind.alarmed() for mind in minds.values()))
        metrics["false_proof"] = float(np.mean(raised))
    return metrics


COUNT_FALSE_PROOFS = ("farkas", "told_radius", "robust")
JURIES = tuple(
    ARMS[name].minds
    for name in ("farkas", "told_radius", "no_quote", "residual_check", "random_check",
                 "proof_then_ridge", "robust")
)
