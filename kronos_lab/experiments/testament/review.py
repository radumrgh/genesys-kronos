"""Independent review: a stronger library, and worlds the author did not try. No verdict here.

    python -m kronos_lab.experiments.testament.review tune [WORLD ...]     # seeds 0 to 2
    python -m kronos_lab.experiments.testament.review score [WORLD ...]    # fresh seeds
    python -m kronos_lab.experiments.testament.review table

The first two skip what ``review.json`` holds.

The testament differs from the library in what is passed on and also in how it is read: its
newborns may blend what the dead knew, and its dead may erase what they doubt, while a reader
of the library must pick one elder. ``BlendingLibrary`` passes on the library's memories and
gives them that reader. It is never told how many directions matter.

Written down before any fresh seed was run. The control explains the testament's lead away
where the 95% interval of (blending minus testament) lies above -0.004, the author's own
margin for "not worse". Expected: it does so in his three worlds. The testament is expected to
lose to some library where half of a garden is common, because it keeps no mean, and where
two peoples live, because one Gaussian prior cannot say "one plane or the other".
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from kronos_lab.core import Claim, judge
from kronos_lab.experiments.testament import arms, controls
from kronos_lab.experiments.testament.body import Life, Prior, live
from kronos_lab.experiments.testament.mechanism import (
    UNLIKELY, Testament, inborn_prior, lag_prior, nobody, regress)
from kronos_lab.experiments.testament.tune import LOCAL, RANDOM, SEEDS, step
from kronos_lab.experiments.zestrea.controls import linear_gram
from kronos_lab.experiments.zestrea.tune import draw
from kronos_lab.experiments.zestrea.world import Ecology, Season, World, unit_rows

RECORD = Path(__file__).parent / "review.json"
FRESH = range(7000, 7010)
FORGOTTEN = 0.05  # an elder trusted less than this leaves the shelf


class BlendingLibrary:
    """The memories of ``memory`` generations, one garden per row, with who trusted them.

    A newborn expects a garden near some elder's, or anywhere the elders' gardens spread:
    ``spread`` 0 is a reader who picks one elder, 1 a reader who only blends them. ``even`` is
    the share of "every direction matters" in the blend, ``candour`` the same share at death.
    ``doubt`` is how much of the trust in all earlier elders is lost with one who is certain
    that the shelf is false. No rank enters anywhere.
    """

    def __init__(self, ecology: Ecology, spread: float, even: float, candour: float,
                 stranger: float, bonus: float, doubt: float, memory: int,
                 hazard: float = 0.0) -> None:
        self.ecology, self.spread, self.even, self.candour = ecology, spread, even, candour
        self.stranger, self.bonus, self.doubt = stranger, bonus, doubt
        self.memory, self.hazard, self.now = memory, hazard, 0
        self.memos = np.zeros((0, ecology.cues))
        self.votes = np.zeros((0, ecology.delays))
        self.trust, self.born = np.zeros(0), np.zeros(0, int)

    @property
    def size(self) -> int:
        return self.memos.size + self.votes.size + self.trust.size

    def _root(self, even: float) -> np.ndarray:
        """Root of the blend: second moment of the memories, mixed with evenness."""
        eye = np.eye(self.ecology.cues) / self.ecology.cues**0.5
        share = (1 - even) * self.trust / self.trust.sum()
        return np.concatenate([self.memos.T * np.sqrt(share), np.sqrt(even) * eye], 1)

    def _reading(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What a newborn makes of the shelf: root of the spread, means, log prior of delays."""
        return (self.spread**0.5 * self._root(self.even), (1 - self.spread)**0.5 * self.memos,
                lag_prior(self.trust @ self.votes / self.trust.sum()))

    def live(self, season: Season) -> Life:
        known = len(self.memos) > 0
        priors = [inborn_prior(season, self.ecology, self.stranger if known else 1.0)]
        if known:
            root, means, lag = self._reading()
            priors.append(Prior(linear_gram(season.cues @ root, 1.0), season.cues @ means.T,
                                lag, np.log(1 - self.stranger)))
        return live(season, priors, self.ecology.noise, self.bonus, self.hazard)

    def generation(self, season: Season) -> Life:
        life = self.live(season)
        for i in range(season.lives):
            self.write(*self.last_words(season.cues[i], life, i))
        self.now += 1
        kept = self.born > self.now - 1 - self.memory
        self._keep(kept if kept.any() else ~kept)
        return life

    def last_words(self, cues: np.ndarray, life: Life, i: int
                   ) -> tuple[np.ndarray, np.ndarray, float]:
        """One elder's gardens, delay and doubt. It reads the shelf as it is at its death."""
        eco, likely = self.ecology, np.flatnonzero(life.lags[i] > UNLIKELY)
        lived = (cues, life.eaten[i], life.felt[i], life.cuts[i])
        cases = [regress(*lived, likely, np.eye(eco.cues) / eco.cues**0.5, eco.noise)]
        logs = [np.full(len(likely), -np.log(eco.delays))]
        if len(self.memos):
            root, means, lag = self._reading()
            cases.append(regress(*lived, likely, root, eco.noise, means))
            logs = [logs[0] + np.log(self.stranger), lag[likely] + np.log(1 - self.stranger)]
        logs = np.array([p + c.log_evidence for p, c in zip(logs, cases, strict=True)])
        chance = np.exp(logs - logs.max())
        chance /= chance.sum()
        delay = np.zeros(eco.delays)
        delay[likely] = chance.sum(0)
        doubt = min(float(chance[0].sum()), 1.0)
        at = int(chance.sum(0).argmax())
        facts = doubt * cases[0].means[at]
        if len(self.memos):
            case = regress(*lived, likely[at : at + 1], self._root(self.candour), eco.noise)
            facts = facts + (1 - doubt) * case.means[0]
        size = np.linalg.norm(facts, axis=1, keepdims=True)
        told = size[:, 0] > 1e-6  # someone who never ate has nothing to tell
        return facts[told] / size[told], delay, doubt

    def write(self, facts: np.ndarray, delay: np.ndarray, doubt: float) -> None:
        self.trust = self.trust * (1 - self.doubt * doubt)
        self._keep(self.trust > FORGOTTEN)
        self.memos = np.concatenate([self.memos, facts])
        self.votes = np.concatenate([self.votes, np.tile(delay, (len(facts), 1))])
        self.trust = np.concatenate([self.trust, np.ones(len(facts))])
        self.born = np.concatenate([self.born, np.full(len(facts), self.now)])

    def _keep(self, chosen: np.ndarray) -> None:
        for name in ("memos", "votes", "trust", "born"):
            setattr(self, name, getattr(self, name)[chosen])


class CappedTestament(Testament):
    """A testament that no death can shout down: a belief counts for one garden at most."""

    __test__ = False

    def write(self, belief: np.ndarray, delay: np.ndarray, *doubts: float) -> None:
        super().write(belief / max(1.0, float(np.linalg.norm(belief))), delay, *doubts)


# --- worlds the author did not try, or tried without tuning again ----------------


@dataclass(frozen=True)
class Place:
    """An ecology, how many peoples share it, and the share of the dead who lie."""

    ecology: Ecology
    peoples: int = 1
    liars: float = 0.0
    loud: float = 1.0  # length of a liar's belief; both libraries cut every memory to 1
    memory: tuple[int, ...] = (1, 2, 3)  # generations a library may keep, for its tuning
    ranks: tuple[int, ...] = ()  # sizes the testament may choose from, if not just one
    like: str = ""  # not tuned: every arm keeps its settings of this world


BASE = replace(Ecology(), generations=60)
WORLDS = {
    "base": Place(BASE),
    "expiry": Place(replace(BASE, gardens=2)),
    "colour": Place(replace(BASE, colour=1.0)),
    # a quarter of the dead tell the same false garden and the same false delay
    "liars": Place(BASE, liars=0.25, ranks=(2, 4)),
    # gardens lie in one of two planes, by birth; together they span four directions
    "peoples": Place(replace(BASE, relevant=4), peoples=2, ranks=(2, 4)),
    # half of every garden is common to all, so facts are partly worth passing on
    "common": Place(replace(BASE, shared=0.5)),
    "eight": Place(replace(BASE, relevant=8)),
    # two deaths between births, 128 deaths in an era
    "few": Place(replace(BASE, lives=2, era=64, generations=256), memory=(8, 16, 32)),
    # the body looks for a new garden at every fourth meal, and the author's garden expires
    # at the 20th; here it expires at the 14th and the 27th
    "off the grid": Place(replace(BASE, gardens=3), like="expiry"),
    # one death in 32 is a liar who claims ten times the certainty anyone can have
    "loud liar": Place(BASE, liars=1 / 32, loud=10.0, like="base"),
}
AUTHORS = ("base", "expiry", "colour")


class TwoPeoples(World):
    """Each life belongs to one people, whose gardens use only its own directions."""

    def people(self, generation: int, lives: int) -> np.ndarray:
        return self._rng(4, generation).integers(2, size=lives)

    def season(self, generation: int, era: int | None = None, lives: int | None = None) -> Season:
        season = super().season(generation, era, lives)
        basis = self._truth_of_era(generation // self.ecology.era if era is None else era)[0]
        inner = season.facts @ basis
        half = np.arange(self.ecology.relevant) >= self.ecology.relevant // 2
        inner = unit_rows(inner * (half == self.people(generation, season.lives)[:, None]))
        facts = inner @ basis.T
        return replace(season, facts=facts,
                       worth=np.matmul(season.cues, facts[:, :, None])[..., 0])


def lie(world: World, generation: int, share: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Who lies, and the garden and delay that all liars of an era agree on."""
    eco, era = world.ecology, generation // world.ecology.era
    liars = world._rng(5, generation).random(eco.lives) < share
    rng = world._rng(6, era)
    garden = unit_rows(rng.standard_normal((1, eco.cues)))
    return liars, garden, int(world.truth(generation)[1] + rng.integers(1, eco.delays)) % eco.delays


def corrupt(culture, world: World, share: float, loud: float = 1.0) -> None:
    """Liars live honestly and lie once, at death, each in the form its culture asks for."""
    honest = "_last_words" if isinstance(culture, controls.Library) else "last_words"
    speak, culture.now_lying = getattr(culture, honest), 0

    def last_words(cues, life, i, *read):
        liars, garden, lag = lie(world, culture.now_lying, share)
        if i == world.ecology.lives - 1:
            culture.now_lying += 1
        if not liars[i]:
            return speak(cues, life, i, *read)
        delay = np.eye(world.ecology.delays)[lag]
        if isinstance(culture, controls.Library):
            return garden, delay
        return (loud * garden.T if isinstance(culture, Testament) else garden), delay, 0.0

    setattr(culture, honest, last_words)


def oracle(place: Place, world: World, settings: Mapping):
    """Told the directions, the delay and, with two peoples, its own."""
    def eat(g: int, season: Season) -> np.ndarray:
        if place.peoples == 1:
            return controls.told_everything(season, world, g, **settings).eaten
        eco, basis = place.ecology, world.truth(g)[0]
        half = np.arange(eco.relevant) >= eco.relevant // 2
        own = half == world.people(g, season.lives)[:, None]
        inner = season.cues @ basis * own[:, None] / (eco.relevant // 2) ** 0.5
        delay = np.where(np.arange(eco.delays) == season.delay, 0.0, -1e9)
        prior = Prior(linear_gram(inner, 1.0), nobody(season), delay, 0.0)
        return live(season, [prior], eco.noise, **settings).eaten
    return eat


CULTURES = {"testament": Testament, "library": controls.Library, "blending": BlendingLibrary,
            "capped": CappedTestament}
FIXED = {"library": {"reread": True}}


def curve(arm: str, place: Place, seed: int, settings: Mapping) -> np.ndarray:
    eco = place.ecology
    world = (TwoPeoples if place.peoples == 2 else World)(eco, seed)
    if arm in CULTURES:
        culture = CULTURES[arm](eco, **{**FIXED.get(arm, {}), **settings})
        if place.liars:
            corrupt(culture, world, place.liars, place.loud)

        def eat(_, season):
            return culture.generation(season).eaten
    elif arm == "bayes":
        def eat(_, season):
            return controls.alone(season, eco, **settings).eaten
    else:
        eat = oracle(place, world, settings)
    seasons = ((g, world.season(g)) for g in range(eco.generations))
    return np.array([season.food(eat(g, season)).mean() for g, season in seasons])


# --- the author's search, for every arm in every world ---------------------------

BLENDING = {"spread": (0.05, 1.0), "even": (0.01, 0.3), "candour": (0.05, 1.0),
            "stranger": (0.02, 0.5), "bonus": (0.05, 2.0), "doubt": (0.03, 1.0)}
ARMS = ("testament", "library", "blending", "bayes", "oracle")
EXTRA = 8  # the author gave the testament and the library eight more steps in his worlds


def space(arm: str, name: str) -> dict:
    place = WORLDS[name]
    out = dict(BLENDING if arm == "blending" else arms.SPACES[arm])
    if arm in ("library", "blending"):
        out["memory"] = list(place.memory)
    if arm == "library":
        out["bonus"] = (0.05, 2.0)
    if arm == "testament" and place.ranks:
        out["rank"] = list(place.ranks)
    return {**out, **arms.HAZARD} if place.ecology.gardens > 1 else out


def tune(arm: str, name: str) -> dict:
    allowed, trials = space(arm, name), []
    for i in range(RANDOM + LOCAL + (EXTRA if name in AUTHORS else 0)):
        rng = np.random.default_rng([i, 79])
        settings = (draw(allowed, rng) if i < RANDOM
                    else step(max(trials, key=lambda t: t["score"])["settings"], allowed, rng))
        food = [curve(arm, WORLDS[name], seed, settings).mean() for seed in SEEDS]
        trials.append({"settings": settings, "score": round(float(np.mean(food)), 5)})
    best = max(trials, key=lambda t: t["score"])
    return {"chosen": best["settings"], "score": best["score"], "trials": trials}


def plan(name: str) -> tuple[str, ...]:
    """The author's arms keep the settings that he found for his own worlds."""
    if WORLDS[name].like:
        return ()
    return ("blending",) if name in AUTHORS else ARMS


def variants(name: str, record: Mapping) -> dict[str, tuple[str, dict]]:
    """What is scored on the fresh seeds: arm and settings under a name."""
    even = {"stranger": arms.EVEN_ODDS}
    if name in AUTHORS:
        his = arms.tuned()[name]
        out = {arm: (arm, his[arm]) for arm in ARMS if arm != "blending"}
        found = json.loads(arms.TUNING_FILE.read_text("utf-8"))[name]["testament"]["chosen"]
        out["testament at tuned odds"] = ("testament", found)  # added after the first scores
        if name == "base":
            out["testament with a cap"] = ("capped", his["testament"])  # added last
        out["testament told rank 8"] = ("testament", {**his["testament"], "rank": 8})
    else:
        out = {arm: (arm, record[arm]["chosen"]) for arm in ARMS if arm != "blending"}
        out["testament at even odds"] = ("testament", {**record["testament"]["chosen"], **even})
    out["blending"] = ("blending", record["blending"]["chosen"])
    out["blending at even odds"] = ("blending", {**record["blending"]["chosen"], **even})
    return out


def who_else_passes(result: Mapping, claims) -> dict[str, list[str]]:
    """Every arm that would have supported a claim in the contender's place, on its numbers."""
    out = {}
    for claim in claims:
        for arm, series in result["arms"].items():
            if arm in (claim.contender, claim.opponent) or claim.metric not in series:
                continue
            values = {arm: series[claim.metric]}
            if claim.opponent:
                values[claim.opponent] = result["arms"][claim.opponent][claim.metric]
            if judge(replace(claim, contender=arm), values).status == "supported":
                out.setdefault(claim.name, []).append(arm)
    return out


def _saved() -> dict:
    return json.loads(RECORD.read_text("utf-8")) if RECORD.exists() else {}


def gain(food: Mapping, arm: str, other: str, part=slice(None)) -> tuple[float, float, float]:
    """Mean paired gain of ``arm`` over ``other`` and its 95% interval, over seeds."""
    values = {a: np.array(food[a])[:, part].mean(1) for a in (arm, other)}
    verdict = judge(Claim("", "", arm, other, 0.0), values)
    return verdict.gain, verdict.ci_low, verdict.ci_high


def table() -> None:
    for name, record in _saved().items():
        food = record.get("food", {})
        print(name, {a: round(float(np.mean(f)), 4) for a, f in food.items()})
        for arm, other in (("testament", "library"), ("blending", "library"),
                           ("blending", "testament"),
                           ("blending at even odds", "testament at even odds"),
                           ("blending at even odds", "testament"),
                           ("blending", "testament at tuned odds"),
                           ("testament with a cap", "testament"),
                           ("testament with a cap", "library"),
                           ("testament told rank 8", "testament")):
            if arm in food and other in food:
                print("   {} - {}: {:+.4f} [{:+.4f}, {:+.4f}]".format(
                    arm, other, *gain(food, arm, other)))


def main(command: str, names: list[str]) -> None:
    if command == "table":
        table()
        return
    for name in names or WORLDS:
        record, place = _saved().get(name, {}), WORLDS[name]
        source = _saved()[place.like] if place.like else record
        food = record.setdefault("food", {}) if command == "score" else {}
        if command == "tune":
            jobs = {arm: lambda arm=arm: record.update({arm: tune(arm, name)})
                    for arm in plan(name) if arm not in record}
        else:
            jobs = {label: lambda label=label, arm=arm, s=s: food.update({label: [
                        [round(float(f), 5) for f in curve(arm, WORLDS[name], seed, s)]
                        for seed in FRESH]})
                    for label, (arm, s) in variants(place.like or name, source).items()
                    if label not in food}
        for label, job in jobs.items():
            job()
            everything = {**_saved(), name: record}  # another process may have added a world
            everything = {w: everything[w] for w in WORLDS if w in everything}
            RECORD.write_text(json.dumps(everything) + "\n", encoding="utf-8")
            got = record[label]["score"] if command == "tune" else np.mean(food[label])
            print(name, label, round(float(got), 4), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
