"""Every arm as a function of (settings, seed, scale), and the range each may be tuned in."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from kronos_lab.experiments.zestrea import controls, network, recurrent, society
from kronos_lab.experiments.zestrea.mechanism import Loom, Rule, live, neutral_rule
from kronos_lab.experiments.zestrea.world import Ecology, Season, World, interaction_features

TUNING_FILE = Path(__file__).parent / "tuning.json"
LINEAR = {"full": Ecology(), "smoke": Ecology(generations=8, era=4)}
NONLINEAR = {name: replace(eco, interaction=0.5) for name, eco in LINEAR.items()}
VILLAGE = {"full": society.Village(), "smoke": society.Village(generations=12, era=6)}
THIN = 6  # arms that learn nothing between lives are scored on every sixth generation
FLOOR = 0.005  # food below this counts as this when ratios are taken

Range = tuple[float, float] | tuple | list  # (low, high) is log-uniform, a list is a choice


def _score(world: World, generations, act: Callable[[int, Season], np.ndarray]) -> np.ndarray:
    seasons = ((g, world.season(g)) for g in generations)
    return np.array([season.food(act(g, season)).mean() for g, season in seasons])


# --- looms in the linear world -------------------------------------------------


def _loom(eco: Ecology, seed: int, s: Mapping, *, read=lambda rule: rule, signed=False,
          foreign=False) -> np.ndarray:
    world = World(eco, seed)
    source = World(eco, seed, stream=1) if foreign else world
    loom = Loom(eco.cues, s.get("rank", eco.relevant), eco.delays, np.random.default_rng([seed, 7]))

    def rule_now() -> Rule:
        if not loom.written:
            return neutral_rule(eco, s["step"])
        return Rule(loom.where, loom.when, 1.0, s["heresy"], s["step"])

    def act(g: int, season: Season) -> np.ndarray:
        rule = rule_now()
        eaten, evidence = live(season, read(rule) if loom.written else rule)
        if foreign:  # the loom grows elsewhere, by the lives of an unrelated people
            _, evidence = live(source.season(g), rule)
        for body in evidence:
            loom.write(body, s["writing"], signed)
        return eaten

    return _score(world, range(eco.generations), act)


def _where_only(rule: Rule) -> Rule:
    return replace(rule, when=np.full_like(rule.when, len(rule.when) ** -0.5))


def _when_only(rule: Rule) -> Rule:
    return replace(rule, heresy=1.0)


def _loom_bayes(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    """The same loom read by a Bayesian body: as strong a learner as the library's readers."""
    world = World(eco, seed)
    loom = Loom(eco.cues, eco.relevant, eco.delays, np.random.default_rng([seed, 7]))

    def act(_: int, season: Season) -> np.ndarray:
        gram = controls.linear_gram(season.cues, 1 / eco.cues)
        delay = np.full(eco.delays, 1 / eco.delays)
        if loom.written:
            inside = controls.linear_gram(season.cues @ loom.where, 1 / eco.relevant)
            gram = (1 - s["heresy"]) * inside + s["heresy"] * gram
            delay = (1 - s["heresy"]) * loom.when**2 + s["heresy"] * delay
        nobody = np.zeros((season.lives, season.meals, 1))
        belief = controls.BeliefFilter(gram, nobody, eco.delays, eco.noise, s.get("fade", 1.0))
        eaten, _ = controls.bayes_live(
            season, [belief], [np.log(delay)[None, :, None]], s["bonus"])
        for body in _raw_evidence(season, eaten, eco.delays):
            loom.write(body, s["writing"])
        return eaten

    return _score(world, range(eco.generations), act)


def _raw_evidence(season: Season, eaten: np.ndarray, delays: int) -> np.ndarray:
    felt = np.stack([season.outcome(t, eaten) for t in range(season.meals)], 1)
    meals = season.cues * eaten[..., None]
    return np.stack(
        [np.matmul(felt[:, None, k:], meals[:, : season.meals - k])[:, 0] for k in range(delays)],
        1,
    )


# --- controls in the linear world ----------------------------------------------


def _solo(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    return _score(World(eco, seed), range(eco.generations),
                  lambda g, season: live(season, neutral_rule(eco, s["step"]))[0])


def _bayes(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    return _score(World(eco, seed), range(0, eco.generations, THIN),
                  lambda g, season: controls.solitary_bayes(
                      season, eco, s["bonus"], fade=s.get("fade", 1.0)))


def _oracle(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    world = World(eco, seed)

    def act(g: int, season: Season) -> np.ndarray:
        features = controls.cue_features(season, world, g)
        if eco.interaction:
            pairs = interaction_features(features * eco.relevant**0.5) / 2**0.5
            features = np.concatenate([(1 - eco.interaction) ** 0.5 * features,
                                       eco.interaction**0.5 * pairs], -1)
        return controls.told_everything(season, eco, features, s["bonus"])

    return _score(world, range(0, eco.generations, THIN), act)


def _library(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    library = controls.ElderLibrary(eco, **s)
    return _score(World(eco, seed), range(eco.generations),
                  lambda g, season: library.generation(season))


def _elite(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    culture = controls.EliteAverage(eco, **s)
    return _score(World(eco, seed), range(eco.generations),
                  lambda g, season: culture.generation(season))


def _pool(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    pool = controls.CentralPool(eco, **s)
    return _score(World(eco, seed), range(eco.generations),
                  lambda g, season: pool.generation(season, g % eco.era == 0))


def _inborn(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    genomes = controls.InbornRule(eco, **s, rng=np.random.default_rng([seed, 7]))
    return _score(World(eco, seed), range(eco.generations),
                  lambda g, season: genomes.generation(season))


def _rl2(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    culture = recurrent.RecurrentCulture(eco, recurrent.RecurrentSettings(**s), seed)
    return _score(World(eco, seed), range(eco.generations),
                  lambda g, season: culture.generation(season))


# --- the plastic network in the nonlinear world --------------------------------


def _net(eco: Ecology, seed: int, s: Mapping, trust: float) -> np.ndarray:
    culture = network.NetCulture(eco, network.NetSettings(**s), trust, seed)
    return _score(World(eco, seed), range(eco.generations),
                  lambda g, season: culture.generation(season))


def _net_bayes(eco: Ecology, seed: int, s: Mapping) -> np.ndarray:
    return _score(
        World(eco, seed), range(0, eco.generations, THIN),
        lambda g, season: controls.solitary_bayes(
            season, eco, s["bonus"], network.interaction_gram(season.cues, eco)))


LOOM = {"writing": (0.03, 0.5), "heresy": (0.01, 0.3), "step": (0.3, 2.0)}
NET_BODY = {"gain": (0.3, 2.0), "step": (0.3, 2.0), "hidden_step": (0.01, 1.0),
            "balance": ["centre", "white"]}
LIBRARY = {"spread": (0.03, 1.0), "keep": [0.25, 0.5, 1.0], "stranger": (0.02, 0.5),
           "bonus": [0.0, 0.25, 0.5, 1.0]}
BONUS = {"bonus": (0.05, 3.0)}
VILLAGE_GENES = {"mutation": (0.02, 0.12), "tournament": [2, 3, 5], "heresy": (0.05, 0.5)}

# arm: (function, tuning ranges)
FOOD_ARMS: dict[str, tuple[Callable, dict]] = {
    "loom": (_loom, LOOM),
    "loom_where_only": (lambda *a: _loom(*a, read=_where_only), LOOM),
    "loom_when_only": (lambda *a: _loom(*a, read=_when_only), LOOM),
    "loom_signed": (lambda *a: _loom(*a, signed=True), LOOM),
    "loom_shuffled": (lambda *a: _loom(*a, foreign=True), LOOM),
    "loom_bayes": (_loom_bayes, {**BONUS, "writing": (0.03, 0.5), "heresy": (0.01, 0.3)}),
    "solo": (_solo, {"step": (0.1, 2.0)}),
    "bayes": (_bayes, BONUS),
    "elite": (_elite, {"step": (0.1, 2.0), "keep": [0.1, 0.25, 0.5, 1.0]}),
    "library": (_library, {**LIBRARY, "memory": [1, 2, 3]}),
    "library_two": (_library, {**LIBRARY, "keep": [2 / 32], "memory": [1]}),
    "inborn": (_inborn, {"heresy": (0.01, 0.5), "step": (0.3, 2.0), "mutation": (0.01, 0.2)}),
    "rl2": (_rl2, {"rate": (1e-3, 3e-2), "signal": ["predict", "predict", "reward"],
                   "products": [True, True, False], "hidden": [32, 64],
                   "memory": [2, 4, 8, 16], "updates": [4, 8],
                   "decay": [0.0, 0.1, 1.0]}),
    "pool": (_pool, {"heresy": (0.003, 0.1), "step": (0.3, 2.0)}),
    "oracle": (_oracle, BONUS),
}
NET_ARMS: dict[str, tuple[Callable, dict]] = {
    "net_loom": (lambda *a: _net(*a, trust=1.0), {
        **NET_BODY, "writing": (0.1, 3.0), "writing_when": (0.03, 0.5), "heresy": (0.01, 0.3),
        "grown": [True, True, False]}),
    "net_linear_loom": (_loom, LOOM),
    "net_solo": (lambda *a: _net(*a, trust=0.0), NET_BODY),
    "net_bayes": (_net_bayes, BONUS),
    "net_oracle": (_oracle, BONUS),
}
GENE_ARMS: dict[str, tuple[dict, dict]] = {
    "genes": ({"cost": 0.0}, VILLAGE_GENES),
    "genes_paid": ({"cost": 0.1}, VILLAGE_GENES),
    "genes_wiped": ({"cost": 0.0, "wiped": True}, VILLAGE_GENES),
    "genes_drift": ({"cost": 0.0, "blind": True}, VILLAGE_GENES),
    "genes_frozen": ({"cost": 0.0, "frozen": True}, {}),
}
ARMS = (*FOOD_ARMS, *NET_ARMS, *GENE_ARMS)
SPACES = {**{k: v[1] for k, v in {**FOOD_ARMS, **NET_ARMS, **GENE_ARMS}.items()}}


def play(arm: str, seed: int, scale: str, settings: Mapping) -> dict[str, float]:
    """All metrics of one arm except those that compare it with others."""
    if arm in GENE_ARMS:
        fixed = dict(GENE_ARMS[arm][0])
        village = replace(VILLAGE[scale], cost=fixed.pop("cost"), **settings)
        food, genes = society.evolve(LINEAR[scale], village, seed, **fixed)
        last = slice(-2 * village.era, None)  # the last two eras
        return {"final_food": food[last].mean(),
                "log_final_food": math.log(max(food[last].mean(), FLOOR)),
                "trust": genes[last, 0].mean(), "writing": genes[last, 1].mean()}
    nonlinear = arm in NET_ARMS
    function = (NET_ARMS if nonlinear else FOOD_ARMS)[arm][0]
    food = float(function((NONLINEAR if nonlinear else LINEAR)[scale], seed, settings).mean())
    prefix = "nonlinear_" if nonlinear else ""
    return {f"{prefix}food": food, f"log_{prefix}food": math.log(max(food, FLOOR))}


@lru_cache(maxsize=1)
def tuned() -> dict[str, dict]:
    record = json.loads(TUNING_FILE.read_text(encoding="utf-8"))
    return {arm: entry["chosen"] for arm, entry in record.items()}


@lru_cache(maxsize=None)
def _played(arm: str, seed: int, scale: str) -> dict[str, float]:
    return play(arm, seed, scale, tuned()[arm])


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    metrics = dict(_played(arm, seed, scale))
    if arm == "loom_shuffled":
        # share of the loom's gain over an ordinary learner that survives a wrong loom
        base = _played("solo", seed, scale)["food"]
        gain = _played("loom", seed, scale)["food"] - base
        metrics["kept_gain"] = (metrics["food"] - base) / max(gain, FLOOR)
    return metrics
