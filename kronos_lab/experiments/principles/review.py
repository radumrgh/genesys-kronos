"""Independent review: a stronger book of recipes, planners that admit what they cannot see, and
villages the author did not try. No verdict here.

    export PRINCIPLES_CACHE=some/folder OMP_NUM_THREADS=1
    python -m kronos_lab.experiments.principles.review tune WORLD KIND [KIND ...]
    python -m kronos_lab.experiments.principles.review score OUT.jsonl "range(2000, 2096)" ARM [ARM ...]
    python -m kronos_lab.experiments.principles.review collect OUT.jsonl [...]   # writes review.json
    python -m kronos_lab.experiments.principles.review table

**Written before any of it was run.** The author's recipe book counts pots. A recipe that was
cooked 3,000 times at one pit then looks proven everywhere, although it was tried in one place
only. ``Stored`` repairs that and nothing else: it knows of every eaten recipe how it did at each
pit, and that a second pit says more than a second pot. No recipe says anything about another one, so
it holds no principle, not even likeness. It gets the search the contender got: 24 trials on seeds 0 to 7,
24 on seeds 0 to 31, five cautions, alone or halfway with the author's book.

What the result will mean, on fresh seeds 2000 to 2095, by the 95% interval of
(neighbours - stored) in ``score``:

- below 0.05 as a whole: storing recipes explains the lead that the third claim asked for;
- above 0.05 as a whole: it does not;
- if it also reaches down to 0: nothing beyond stored recipes has been shown.

``one_recipe`` and ``neighbours_blind`` are the same two learners made blind to the look of a pit. If they
do as well, what was learned is one good recipe for the whole valley.

``truth_averaged`` and ``told_averaged`` test the author's reading that the form is worth little.
His references plan as if the two hidden numbers of a pit were at their average. These average the
food over what cannot be seen, and over several fits.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve

from kronos_lab.core import Claim, judge
from kronos_lab.experiments.principles import arms, controls, learners, planner, recipes, tune, valley
from kronos_lab.experiments.principles.adapter import prototype, valley_of
from kronos_lab.experiments.principles.valley import Heap, Lesson, Plan

FOLDER = Path(__file__).parent
SETTINGS, RECORD = FOLDER / "review_tuning.json", FOLDER / "review.json"
FRESH_SEEDS = range(2000, 2096)
BLIND = 1000.0  # looks this far apart still count as the same

# --- the stronger control --------------------------------------------------------


class Stored(learners.Neighbours):
    """What each eaten recipe gave at each pit, and nothing about any other recipe.

    ``sight`` and ``apart`` mean the same as for ``neighbours``: how far a look reaches, and the
    share of what a pot says that holds at its own pit only. ``level`` is how much pits differ for all
    recipes alike, so that a good recipe eaten at a poor pit is not blamed. ``low`` is how far
    below the average pot an unproven recipe is taken to be.
    """

    def __init__(self, heap: Heap, seed: int, settings: Mapping):
        self.s = s = settings
        self.scale = learners.Scale(heap, s["scale"])
        self.scale.centre -= s["low"] * self.scale.width
        self.look = heap.look
        self.seen = self._recipe_features(recipes.number(heap.recipe))
        same = heap.pit[:, None] == heap.pit[None]
        prior = self._prior(self.seen, self.seen) * self._sight(heap.look, same) + s["level"] * same
        noise = self.scale.noise**2 / heap.count + s["doubt"] ** 2
        inverse = cho_solve(cho_factor(prior + np.diag(noise), lower=True), np.eye(len(noise)))
        self.answer = (inverse @ (self.scale.target + s["low"])).astype(np.float32)
        self.inverse = inverse.astype(np.float32)
        self.pits = [np.flatnonzero(heap.pit == pit) for pit in range(heap.pit.max() + 1)]

    def _recipe_features(self, rows):
        return np.asarray(rows)

    def _prior(self, a, b):
        return (a[:, None] == b[None]).astype(np.float64)


class Fitted(learners.Neighbours):
    """A try at a better learner: ``neighbours`` that finds out in each valley what makes recipes alike.

    The author's scales are the same everywhere. Here each treatment and each place in a recipe gets its own
    weight, and they, the reach of a look and the two errors are fitted to the lesson by the probability
    of what was eaten. ``loose`` is how far they may stray from the author's values, in logarithms.
    It is told no more than ``neighbours``.
    """

    ROUNDS, PACE = 40, 0.15

    def __init__(self, heap: Heap, seed: int, settings: Mapping):
        plain = learners.counts()[recipes.number(heap.recipe)].double()
        scale = learners.Scale(heap, settings["scale"])
        target, look = torch.tensor(scale.target), torch.tensor(heap.look)
        luck = torch.tensor(np.broadcast_to(scale.noise**2 / heap.count, len(target)).copy())
        same = torch.tensor(heap.pit[:, None] == heap.pit[None]).double()
        far = torch.cdist(look, look) ** 2
        share = settings["apart"] / (1 - settings["apart"])
        middle = torch.tensor(np.log([settings["order"], settings["amount"], settings["sight"], share,
                                      settings["doubt"], *[1 / settings["near"]] * 6, *[1.0] * 5]))
        moved = torch.zeros_like(middle, requires_grad=True)
        optimiser = torch.optim.Adam([moved], lr=self.PACE)
        for _ in range(self.ROUNDS):
            known = (middle + moved).exp()
            gap = torch.cdist(*[plain * self.sizes(known)] * 2, compute_mode="use_mm_for_euclid_dist")
            apart = known[3] / (1 + known[3])
            sight = (1 - apart) * torch.exp(-far / (2 * known[2] ** 2)) + apart * same
            whole = torch.exp(-(gap**2) / 2) * sight + torch.diag(luck + known[4] ** 2 + 1e-6)
            root = torch.linalg.cholesky(whole)
            answer = torch.linalg.solve_triangular(root, target[:, None], upper=False)
            loss = (answer**2).sum() / 2 + root.diagonal().log().sum()
            optimiser.zero_grad()
            (loss + (moved**2).sum() / (2 * settings["loose"] ** 2)).backward()
            optimiser.step()
        known = (middle + moved).exp().detach()
        self.size = self.sizes(known).numpy().astype(np.float32)
        super().__init__(heap, seed, {
            **settings, "near": 1.0, "sight": float(known[2]), "apart": float(known[3] / (1 + known[3])),
            "doubt": float((known[4] ** 2 + 1e-6) ** 0.5)})

    @staticmethod
    def sizes(known: torch.Tensor) -> torch.Tensor:
        """One size for each count: places, orders, amounts and their squares, the total, the constant."""
        order, amount, treatment, place = known[0], known[1], known[5:11], known[11:]
        return torch.cat([
            (place[:, None] * treatment.repeat_interleave(2)).flatten(),
            order * (treatment[:, None] * treatment).sqrt().flatten(),
            amount * treatment, amount * treatment, amount * treatment.mean()[None], known.new_zeros(1)])

    def _recipe_features(self, rows):
        return learners.counts()[rows].numpy() * self.size


MINDS = {**learners.LEARNERS, "stored": Stored, "fitted": Fitted}
SPACES = {**tune.SPACES, "stored": {
    "scale": ["sqrt", "log"], "sight": (0.1, 5.0), "apart": (0.03, 0.9), "level": (0.01, 3.0),
    "low": (0.05, 3.0), "doubt": (0.03, 0.6)}}

# --- villages the author did not try ---------------------------------------------

VILLAGES = {  # share of pots that vary a recipe, most pots, ticks they may take
    "village30000": (None, 30_000, 8_000), "varied15000": (0.5, 15_000, 8_000)}


def lesson(seed: int, source: str) -> Lesson:
    if source not in VILLAGES:
        return valley.lesson(seed, source)
    exploring, most, until = VILLAGES[source]

    def live():
        proto = prototype()
        kind, settings = proto.arms.ARMS["watch"]
        settings = dict(settings) | ({} if exploring is None else {"eps": exploring})
        world = proto.world.Craft(valley_of(seed), proto.config)
        people = kind(world, valley_of(seed), **settings)
        pots, looks = [], {}
        for _ in range(until):
            looks |= {int(pit): look.copy() for pit, look in zip(world.pit_id, world.look, strict=True)}
            news, born = world.step(*people.act())
            people.after(news, born)
            pots += [(int(e[4]), e[5].copy(), float(e[6])) for e in news if e[1] == "ate"]
            if len(pots) >= most:
                break
        return pots[:most], looks

    pots, looks = valley.cached(f"review-{source}-{seed}", live)
    pits, eaten, food = zip(*pots, strict=True)
    return Lesson(np.array(pits), np.array(eaten), np.array(food), {p: looks[p] for p in set(pits)})


# --- planning over what cannot be seen -------------------------------------------


def _roots(look: np.ndarray | None, count: int, rng: np.random.Generator) -> np.ndarray:
    """Roots that could look like this, for someone who knows where pits lie. No look: any pit."""
    c, shift = prototype().config, np.array([1.3, -1.1, 0.9, -0.8])
    middle, spread = c.raw * shift, np.full(4, c.spread)
    if look is not None:
        trust = 1 / (1 / c.spread**2 + 1 / c.see**2)
        middle[:2] = trust * (middle[:2] / c.spread**2 + look / c.see**2)
        spread[:2] = trust**0.5
    return (middle + rng.normal(size=(count, 4)) * np.hypot(spread, c.batch)).astype("f4")


def every_food(physics, root: np.ndarray) -> np.ndarray:
    """Food of all recipes from one root, in the order of ``recipes.table()``."""
    moves, level, out = recipes.MOVES, root[None], [physics.food(root[None])]
    for _ in range(recipes.STEPS):
        level = physics.apply(np.repeat(level, moves, 0), np.tile(np.arange(moves), len(level)))
        out.append(physics.food(level))
    return np.concatenate(out)


def averaged_plan(guesses: Sequence, eaten: np.ndarray | None = None, blind: bool = False,
                  first: int = 16, then: int = 256, leaders: int = 80) -> Plan:
    """The recipe with the most food per tick on average over possible roots and guesses of the
    principles. ``eaten`` keeps it to those recipes, ``blind`` hides the look."""
    ticks, table = recipes.ticks(), recipes.table()
    allowed = np.arange(recipes.COUNT) if eaten is None else eaten
    known: dict = {}

    def average(rows, look, count, rng):
        total = np.zeros(len(rows))
        for i, root in enumerate(_roots(look, count, rng)):
            total += guesses[i % len(guesses)].cook(np.tile(root, (len(rows), 1)), table[rows])
        return total / count

    def plan(look):
        key = None if blind else tuple(np.asarray(look).tolist())
        if key not in known:
            rng, seen = np.random.default_rng(7), None if blind else np.asarray(look)
            if eaten is None:
                food = sum(every_food(guesses[i % len(guesses)], root)
                           for i, root in enumerate(_roots(seen, first, rng)))
                best = np.argpartition(-food / ticks, leaders)[:leaders]
            else:
                best = allowed
            food = average(best, seen, then, rng)
            top = int((food / ticks[best]).argmax())
            known[key] = table[best[top]], float(food[top])
        return known[key]

    return plan


def told_fits(given: Lesson, seed: int, members: int = 12, keep: int = 6, steps: int = 700) -> list:
    """Several fits by someone told what the prototype's fitter is told (``controls.told_fit``).

    Each member believes a slightly different prior and slightly different pots, as far off as the
    prior and the luck allow. So where the lesson says little the members disagree.
    """
    proto, heap = prototype(), valley.heap(given)
    c, w = proto.config, proto.world
    rng = torch.Generator().manual_seed(valley_of(seed) % 2**31)

    def tensor(values):
        return torch.tensor(np.asarray(values), dtype=torch.float32)

    def around(centre, spread):
        return centre + spread * torch.randn(members, *centre.shape, generator=rng)

    _, first = np.unique(heap.pit, return_index=True)
    looks, trust = heap.look[first], 1 / (1 / c.spread**2 + 1 / c.see**2)
    middle = np.tile(c.raw * np.array([1.3, -1.1, 0.9, -0.8]), (len(looks), 1))
    middle[:, :2] = trust * (middle[:, :2] / c.spread**2 + looks / c.see**2)
    usual = [tensor(a) for a in (w.B0, w.B1, w.G0, w.H0, middle)]
    spreads = [0.7 * c.phys] * 3 + [0.5 * c.phys, tensor([trust**0.5] * 2 + [c.spread] * 2)]
    believed = [around(a, b) for a, b in zip(usual, spreads, strict=True)]
    unknown = [a.clone().requires_grad_() for a in believed]
    pit, eaten, dose = torch.tensor(heap.pit), torch.tensor(heap.recipe), tensor(w.DOSE)
    food, unsure = tensor(np.sqrt(heap.food)), tensor(0.12**2 / heap.count + 0.05**2)
    heard = around(food, unsure.sqrt())
    rows, some = len(food), torch.arange(members)[:, None]

    def misfit(pick, seen, centres):
        push, other, line, edge, roots = unknown
        line = line / line.norm(dim=-1, keepdim=True)
        state = roots[some, pit[pick]]
        for j in range(recipes.STEPS):
            move = eaten[pick, j]
            kind = move.clamp(min=0) // 2
            side = (line[some, kind] * state).sum(-1) - edge[some, kind]
            gate = torch.sigmoid(c.beta * side)[..., None]
            amount = ((move >= 0) * dose[move.clamp(min=0) % 2])[..., None]
            state = state + amount * (gate * push[some, kind] + (1 - gate) * other[some, kind])
        guess = (c.base + (1 + (state**2).sum(-1) / c.width**2) ** -2).sqrt()
        error = ((guess - torch.gather(seen, 1, pick)) ** 2 / (2 * unsure[pick])).mean(1) * rows
        return error + sum((((a - b) / d) ** 2).flatten(1).sum(1) / 2
                           for a, b, d in zip(unknown, centres, spreads, strict=True))

    optimiser = torch.optim.Adam(unknown, lr=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, eta_min=0.003)
    for _ in range(steps):
        pick = torch.randint(rows, (members, min(400, rows)), generator=rng)
        optimiser.zero_grad()
        (misfit(pick, heard, believed).sum() / rows).backward()
        optimiser.step()
        schedule.step()
    with torch.no_grad():
        plain = [a.expand(members, *a.shape) for a in (*usual, food)]
        final = misfit(torch.arange(rows).expand(members, -1), plain[-1], plain[:-1])
    out = []
    for m in final.argsort()[:keep].tolist():
        guess = w.Physics(0, c)
        guess.B, guess.B2, guess.G, guess.H = (a[m].detach().numpy() for a in unknown[:4])
        guess.G = guess.G / np.linalg.norm(guess.G, axis=1, keepdims=True)
        out.append(guess)
    return out


# --- every arm of the review -----------------------------------------------------


@lru_cache(maxsize=None)
def chosen(kind: str, world: str) -> tuple[dict, tuple | None]:
    """Settings and guard: from the search of this review if there was one, else the author's."""
    found = json.loads(SETTINGS.read_text("utf-8")) if SETTINGS.exists() else {}
    entry = found.get(f"{kind}@{world}") or (found.get(f"{kind}@{arms.LESSON}")
                                             if kind in ("stored", "fitted") else None)
    if entry:
        return entry["settings"], arms.read_guard(entry["guard"])
    return arms.chosen(kind)


_FITS: dict = {}


def plan_of(name: str, given: Lesson, seed: int, world: str) -> Plan:
    heap = valley.heap(given)
    eaten = np.unique(recipes.number(given.recipe))
    if name in ("told", "told_careful"):
        return arms.plan_of(name, given, seed)
    if name == "truth":
        return controls.told_plan(valley.physics(seed))
    if name in ("truth_averaged", "one_true_recipe", "truth_averaged_eaten"):
        return averaged_plan([valley.physics(seed)], eaten if name.endswith("eaten") else None,
                             blind=name == "one_true_recipe")
    if name in ("told_averaged", "told_averaged_eaten"):
        if (seed, world) not in _FITS:
            _FITS.clear()
            _FITS[seed, world] = told_fits(given, seed)
        return averaged_plan(_FITS[seed, world], eaten if name.endswith("eaten") else None)
    kind = {"one_recipe": "stored", "neighbours_blind": "neighbours"}.get(name, name)
    settings, guard = chosen(kind, world)
    if kind == "recipes":
        return controls.recipe_book(heap, settings)
    if name != kind:
        settings, guard = {**settings, "sight": BLIND}, (*guard[:2], False)
    return arms.guarded(MINDS[kind](heap, seed, settings), heap, guard)


# --- a village at pits that no lesson ever mentioned -----------------------------

NEW_GROUND = 300  # number of its first pit


def new_ground(make: Callable, seed: int) -> float:
    """Food per place and tick, as in ``score``, in the same valley but at other pits."""
    proto, ticks = prototype(), valley.TICKS

    class Elsewhere(proto.world.Craft):
        def _open(self, place):
            self.npit = self.npit or NEW_GROUND
            super()._open(place)

    world = Elsewhere(valley_of(seed), proto.config)
    people, made = make(world, valley_of(seed)), 0.0
    for tick in range(ticks):
        people.after(*world.step(*people.act()))
        if tick >= valley.SCORED_FROM:
            made += world.made.sum()
    return made / (ticks - valley.SCORED_FROM) / proto.config.N


@lru_cache(maxsize=64)
def scale_elsewhere(seed: int) -> tuple[float, float]:
    return valley.cached(f"review-elsewhere-{seed}", lambda: tuple(
        new_ground(valley._named(arm), seed) for arm in ("random", "oracle")))


def elsewhere(make: Callable, seed: int) -> float:
    low, high = scale_elsewhere(seed)
    return (new_ground(make, seed) - low) / (high - low)


def live(arm: str, seed: int) -> dict[str, float]:
    """The author's measures, ``elsewhere``, and ``kinds``: different recipes at 24 new pits."""
    started = time.process_time()
    name, _, world = arm.partition("@")
    world = world or arms.LESSON
    if name in ("rule", "watch"):
        out = valley.village(name, seed)
        out["elsewhere"] = elsewhere(valley._named(name), seed)
    else:
        given = lesson(seed, world)
        eaten = np.unique(recipes.number(given.recipe))
        plan = plan_of(name, given, seed, world)
        out = valley.village_with(plan, seed, eaten=eaten)
        out["elsewhere"] = elsewhere(valley.followers(plan), seed)
        out["kinds"] = len({tuple(plan(valley.physics(seed).pit(pit)[1])[0].tolist())
                            for pit in valley.FRESH_PITS})
        out["eaten"] = len(eaten)
    out["cpu"] = time.process_time() - started
    return {key: round(float(value), 5) for key, value in out.items()}


# --- the search, by the author's rules -------------------------------------------


def forecast_elsewhere(plan: Plan, seed: int) -> float:
    """``valley.forecast`` at pits that no lesson mentions."""
    truth = valley.physics(seed)

    class Moved(type(truth)):
        def __init__(self):
            vars(self).update(vars(truth))

        def pit(self, name):
            return super().pit(name + NEW_GROUND)

    moved, scale, usual = Moved(), scale_elsewhere(seed), (valley.physics, valley._scale)
    try:
        valley.physics, valley._scale = lambda _: moved, lambda *_: scale
        return valley.forecast(plan, seed)
    finally:
        valley.physics, valley._scale = usual


def trial(kind: str, settings: Mapping, world: str, seed: int) -> dict[str, float]:
    heap = valley.heap(lesson(seed, world))
    forecast = valley.forecast if world == arms.LESSON else forecast_elsewhere
    if kind == "recipes":
        return {"none": forecast(controls.recipe_book(heap, settings), seed)}
    mind, rows = MINDS[kind](heap, seed, settings), planner.candidates(heap, 0)
    book = controls.Book(heap, chosen("recipes", world)[0])
    return {f"{caution},0{name}": forecast(plan, seed)
            for name, whole in (("", mind), (",book", controls.WithBook(mind, book)))
            for (caution, _), plan in planner.planners(
                whole, heap, [(c, 0) for c in tune.CAUTIONS], rows).items()}


def search(kind: str, world: str, seeds: range, first: Mapping | None, stream: int,
           trials: int = 24, random: int = 16) -> list[dict]:
    done: list[dict] = []
    for i in range(trials):
        rng = np.random.default_rng([i, stream])
        settings = (first if first and i == 0 else tune.draw(SPACES[kind], rng) if i < random
                    else tune.step(max(done, key=lambda t: t["score"])["settings"], SPACES[kind], rng))
        rows = [trial(kind, settings, world, seed) for seed in seeds]
        guard, score = tune.best_guard(rows)
        done.append({"settings": dict(settings), "guard": guard, "score": round(score, 4),
                     "seeds": len(rows)})
        print(world, kind, i, guard, round(score, 4), dict(settings), flush=True)
    return done


def tune_all(world: str, kinds: Sequence[str]) -> None:
    """The contender's budget for ``stored`` on the author's lesson. In other worlds every kind starts
    from its settings for that lesson and gets 12 trials on seeds 0 to 15, scored at pits outside the
    lesson: 30,000 pots last so long that they come from the very pits that ``score`` counts."""
    for kind in kinds:
        if world == arms.LESSON:
            one = search(kind, world, range(8), None, 94)
            two = search(kind, world, range(32), max(one, key=lambda t: t["score"])["settings"], 95)
        else:
            one, two = [], search(kind, world, range(16), chosen(kind, arms.LESSON)[0], 96, 12, 8)
        found = json.loads(SETTINGS.read_text("utf-8")) if SETTINGS.exists() else {}
        found[f"{kind}@{world}"] = {**max(two, key=lambda t: t["score"]), "trials": one + two}
        SETTINGS.write_text(json.dumps(found, indent=1) + "\n", "utf-8")


def inventions(mind: learners.Neighbours, cautions: Sequence[float], leaders: int = 200) -> dict:
    """Plans that may cook any of the 271,453 recipes. ``planner`` would need too much memory for the lesson of
    a varied village, so doubt is worked out only for the recipes with the highest promise."""
    ticks, every = recipes.ticks(), np.arange(recipes.COUNT)
    mean = np.concatenate([np.stack([alike[:, pit] @ mind.answer[pit] for pit in mind.pits], 1) for alike in (
        mind._prior(mind._recipe_features(part), mind.seen).astype(np.float32)
        for part in np.array_split(every, 40))])
    known: dict = {}

    def choose(look):
        sight = mind._sight(look, 0.0)[0].astype(np.float32)
        middle = mean @ sight[[pit[0] for pit in mind.pits]]
        food = mind.scale.food(torch.tensor(middle)).numpy()
        best = np.argpartition(-food / ticks, leaders)[:leaders]
        cross = mind._prior(mind._recipe_features(best), mind.seen).astype(np.float32) * sight
        doubt = np.sqrt(np.maximum(1 - ((cross @ mind.inverse) * cross).sum(1), 0) / 2)
        both = mind.scale.food(torch.tensor(middle[best] + np.array([[1], [-1]], np.float32) * doubt))
        out = {}
        for caution in cautions:
            safe = (both.mean(0) - caution * both.std(0)).numpy()
            top = int((safe / ticks[best]).argmax())
            out[caution] = recipes.table()[best[top]], float(safe[top])
        return out

    def plan_with(caution):
        def plan(look):
            key = tuple(np.asarray(look).tolist())
            if key not in known:
                known[key] = choose(look)
            return known[key][caution]
        return plan

    return {caution: plan_with(caution) for caution in cautions}


def invent(world: str, seeds: Sequence[int]) -> None:
    """Does a more varied diet let the contender cook what nobody ate? Tuning seeds, quick forecast at new pits."""
    cautions = (0.5, 1.0, 2.0)
    for seed in seeds:
        heap = valley.heap(lesson(seed, world))
        mind = MINDS["neighbours"](heap, seed, chosen("neighbours", world)[0])
        eaten = planner.planners(mind, heap, [(c, 0) for c in cautions])
        free = inventions(mind, cautions)
        row = {"world": world, "seed": seed}
        row |= {f"eaten,{c}": round(forecast_elsewhere(eaten[c, 0], seed), 4) for c in cautions}
        row |= {f"all,{c}": round(forecast_elsewhere(free[c], seed), 4) for c in cautions}
        print(json.dumps(row), flush=True)


class _OwnLuck(learners.Scale):
    """The luck of a pot estimated from the lesson, and food without floor or ceiling. The author hands
    his learners 0.2, which is the true value, and bounds just outside the true range."""

    luck = 0.2

    def __init__(self, heap, name):
        super().__init__(heap, name)
        self.noise = self.noise * self.luck / 0.2

    def food(self, out):
        seen = out * self.width + self.centre
        return seen.exp() if self.log else seen**2


def _uninstructed(seed: int) -> Lesson:
    """The village's pots if nobody were born with the prototype's instinct, which was tuned on 40 valleys
    and so holds something of what all valleys share."""
    proto = prototype()
    agents, usual = proto.agents, proto.agents._I
    agents._I = usual[0], np.full_like(usual[1], -1), np.full_like(usual[2], controls.PLAIN)
    agents._C.clear()
    try:
        pots, looks = proto.principles.pots("watch", valley_of(seed), proto.config, valley.VILLAGE_UNTIL)
    finally:
        agents._I = usual
        agents._C.clear()
    pits, eaten, food = zip(*pots[:15_000], strict=True)
    return Lesson(np.array(pits), np.array(eaten), np.array(food), {p: looks[p] for p in set(pits)})


def handed(seeds: Sequence[int]) -> None:
    """What the contender owes to numbers it was handed, and to the instinct of those who cooked."""
    (settings, guard), book = arms.chosen("neighbours"), arms.chosen("recipes")[0]

    def contender(heap, seed):
        mind = learners.Neighbours(heap, seed, settings)
        return valley.forecast(arms.guarded(mind, heap, guard), seed)

    for seed in seeds:
        given = lesson(seed, arms.LESSON)
        heap, bare = valley.heap(given), valley.heap(_uninstructed(seed))
        where = np.unique(np.column_stack([given.pit, given.recipe]), axis=0, return_inverse=True)[1].ravel()
        spread = np.log(given.food) - heap.log_food[where]
        _OwnLuck.luck = float((spread @ spread / (len(where) - len(heap.count))) ** 0.5)
        row = {"seed": seed, "luck": _OwnLuck.luck, "neighbours": contender(heap, seed),
               "recipes": valley.forecast(controls.recipe_book(heap, book), seed),
               "neighbours, no instinct": contender(bare, seed),
               "recipes, no instinct": valley.forecast(controls.recipe_book(bare, book), seed)}
        usual, learners.Scale = learners.Scale, _OwnLuck
        try:
            row["neighbours, own luck"] = contender(heap, seed)
        finally:
            learners.Scale = usual
        print(json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)


def rescue() -> None:
    """The better learner on the author's tuning seeds, with two amounts of freedom."""
    settings = arms.chosen("neighbours")[0]
    done = []
    for loose in (0.3, 1.0):
        rows = [trial("fitted", {**settings, "loose": loose}, arms.LESSON, seed)
                for seed in tune.SECOND_SEEDS]
        guard, score = tune.best_guard(rows)
        done.append({"settings": {**settings, "loose": loose}, "guard": guard, "score": round(score, 4),
                     "rows": [round(float(row[guard]), 4) for row in rows]})
        print(loose, guard, round(score, 4), flush=True)
    found = json.loads(SETTINGS.read_text("utf-8"))
    found[f"fitted@{arms.LESSON}"] = {**max(done, key=lambda t: t["score"]), "trials": done}
    SETTINGS.write_text(json.dumps(found, indent=1) + "\n", "utf-8")


# --- records ---------------------------------------------------------------------


def score(path: Path, seeds: Sequence[int], names: Sequence[str]) -> None:
    done = {(r["arm"], r["seed"]) for r in read(path)}
    for seed in seeds:
        for arm in names:
            if (arm, seed) not in done:
                row = {"arm": arm, "seed": seed, **live(arm, seed)}
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()] if path.exists() else []


def collect(paths: Sequence[Path]) -> None:
    out: dict = {}
    for row in sorted((r for path in paths for r in read(path)), key=lambda r: r["seed"]):
        series = out.setdefault(row["arm"], {})
        for key, value in row.items():
            if key not in ("arm", "cpu", "seed"):
                series.setdefault(key, {})[str(row["seed"])] = value
    RECORD.write_text(json.dumps(out, separators=(",", ":")) + "\n", "utf-8")


def gain(record: Mapping, metric: str, one: str, other: str | None = None, needed: float = 0.0):
    """The paired gain with its interval, over the seeds both arms were run on."""
    seeds = sorted(set(record[one][metric]) & set(record[other or one][metric]))
    values = {arm: [record[arm][metric][s] for s in seeds] for arm in filter(None, (one, other))}
    return judge(Claim("", metric, one, other, needed), values)


def table(record: Mapping) -> None:
    def cell(metric, *names):
        v = gain(record, metric, *names)
        return f"{v.gain:.3f} [{v.ci_low:.3f}, {v.ci_high:.3f}] n={v.seeds}"

    for arm in record:
        extra = {k: round(float(np.mean(list(v.values()))), 3) for k, v in record[arm].items()
                 if k not in ("score", "elsewhere")}
        print(f"{arm:32s} {cell('score', arm)}  elsewhere {cell('elsewhere', arm)}  {extra}")
    print()
    for one in record:
        for other in record:
            world = one.partition("@")[2] == other.partition("@")[2]
            if world and one != other and other.partition("@")[0] in ("stored", "recipes", "neighbours"):
                print(f"{one} - {other}: {cell('score', one, other)}  elsewhere "
                      f"{cell('elsewhere', one, other)}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "tune":
        tune_all(rest[0], rest[1:])
    elif what == "invent":
        invent(rest[0], list(eval(rest[1])))
    elif what == "handed":
        handed(list(eval(rest[0])))
    elif what == "rescue":
        rescue()
    elif what == "score":
        score(Path(rest[0]), list(eval(rest[1])), rest[2:])
    elif what == "collect":
        collect([Path(p) for p in rest])
    else:
        table(json.loads(RECORD.read_text("utf-8")))
