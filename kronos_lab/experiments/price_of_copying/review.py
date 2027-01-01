"""Independent review of the price of copying. Shares no code with the author's modules.

    python -m kronos_lab.experiments.price_of_copying.review run FOLDER WORLD FIRST LAST
    python -m kronos_lab.experiments.price_of_copying.review gather FOLDER
    python -m kronos_lab.experiments.price_of_copying.review report FOLDER_OF_THE_AUTHORS_PIECES

The frozen prototype is copied to a temporary folder and loaded from there, so that its number
of treatments can be changed. Villages, controls, instruments and the exam are written anew.

Fixed before any fresh valley was run (tuning valleys from 700,
fresh ones from 3000):

- Sets of pots are compared only inside a valley, with a 95% interval over valleys, and
  against the author's own line of 0.05.
- Good pots are set apart along two lines at equal promised food: does a recipe repeat, and
  does it stay close to what the village cooks? ``village``, ``far_repeated``, ``near_once``
  and ``far_once`` are the four corners. If repeating is what costs knowledge, ``far_repeated``
  is as poor as the village and ``near_once`` as rich as ``far_once``.
- "All copy" is a weak dose in the prototype. Its people look at a neighbour in a tenth of
  their decisions and go on trying things as before: on tuning valleys the copiers' 1,500 pots
  hold as many distinct ones as the loners'. ``rich`` is the prototype's other copier: it cooks
  what the richest person cooked last. That halves the distinct pots. Loners and ``rich`` are
  compared on pits and quotas of their own. If they differ by 0.05, "copying costs no
  knowledge" holds for looking at neighbours and not for imitation.
- Equal time (all pots of the run) is measured again for loners, watchers and ``rich``.
- 300 pots per set as well, for loners, watchers and the two ``far`` sets.
- Changed worlds: the first 12 fresh valleys, the arms that carry the author's claims.
- Expected after nine tuning valleys (700 to 707 and 720): the search used here finds accounts
  as good as the truth from 1,500 pots of any set, so most of the author's cost of sameness
  should be gone.

Added after 20 fresh valleys had been looked at. There ``rich`` cost 0.058 [-0.021, 0.137] of
knowledge at equal pots, which decides nothing. So this one question gets valleys of its own
(world ``long``, valleys 4000 to 4159, all run whatever they show): **does imitation cost at
least 0.05 of knowledge at equal pots and pits (``loners_beside_rich`` minus ``rich``, reader
told the form)?** The spread of 0.17 seen so far gives an interval of about 0.027 each way. The
author's copying and sameness contrasts are repeated on the same valleys.

The last five points of the list were left out of the first commit by a failed edit. They were
added minutes after the fresh run had started and before any of its output was opened.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t

from village_sim.rng import stable_seed

PROTOTYPE = Path(__file__).resolve().parents[3] / "docs" / "world" / "prototype"
TICKS, EQUAL, FEW, UNSEEN, EXAM = 3000, 1500, 300, 9000, 20
FIRST_FRESH = 3000

# name of a world: what differs from Craft
WORLDS: dict[str, dict] = {
    "craft": {},
    "long": {},  # Craft again, more valleys and fewer sets
    "null": {},
    "soft": {"beta": 1.0},
    "sharp": {"beta": 12.0},
    "quiet": {"luck": 0.08},
    "loud": {"luck": 0.5},
    "five": {"treatments": 5},  # with fewer, some roots are beyond help
    "eight": {"treatments": 8},
    "quick": {"stock": 1100.0},
    "slow": {"stock": 18000.0},
}


# --- the world, loaded from a copy of the frozen files --------------------------------


@lru_cache(maxsize=2)
def load(name: str):
    """World module, controller module and settings of one named world."""
    changes = dict(WORLDS[name])
    treatments = changes.pop("treatments", 6)
    folder = Path(tempfile.mkdtemp(prefix="review_"))
    for file in ("world.py", "agents.py", "make_instinct.py", "instinct.npz"):
        shutil.copy(PROTOTYPE / file, folder / file)
    text = (folder / "world.py").read_text("utf-8")
    assert "K,D,L,DIM=6,2,5,4" in text
    (folder / "world.py").write_text(text.replace("K,D,L,DIM=6,2,5,4", f"K,D,L,DIM={treatments},2,5,4"))
    if name in ("soft", "sharp", "five", "eight"):  # what everybody is born with must fit the world
        subprocess.run([sys.executable, "make_instinct.py", repr(changes)], cwd=folder, check=True,
                       stdout=subprocess.DEVNULL)
    kept = {key: sys.modules.pop(key, None) for key in ("world", "agents")}
    modules = []
    for file in ("world", "agents"):
        spec = importlib.util.spec_from_file_location(file, folder / f"{file}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[file] = module
        spec.loader.exec_module(module)
        modules.append(module)
    modules[1].instinct()
    for key, old in kept.items():
        sys.modules.pop(key, None)
        if old is not None:
            sys.modules[key] = old
    shutil.rmtree(folder)
    return modules[0], modules[1], modules[0].Cfg(fixed_pits=True, **changes)


@dataclass
class Pots:
    pit: np.ndarray
    recipe: np.ndarray
    food: np.ndarray

    def pick(self, rows) -> Pots:
        return Pots(self.pit[rows], self.recipe[rows], self.food[rows])


class Valley:
    def __init__(self, name: str, seed: int) -> None:
        self.name, self.seed = name, stable_seed("review", "price_of_copying", seed)
        self.world, self.agents, self.c = load(name)
        self.physics = self.world.Physics(self.seed, self.c)
        self.null, self.own = name == "null", {}

    def rules(self, pit: int):
        """How treatments work at this pit: the same everywhere, except in the null world."""
        if not self.null:
            return self.physics
        if pit not in self.own:
            self.own[pit] = self.world.Physics(stable_seed("review null", self.seed, int(pit)), self.c)
        return self.own[pit]

    def root(self, pit: int) -> np.ndarray:
        return self.physics.pit(int(pit))[0]

    def look(self, pit: int) -> np.ndarray:
        return self.physics.pit(int(pit))[1]

    @lru_cache(maxsize=None)  # noqa: B019 - one short-lived valley
    def oracle(self, pit: int):
        recipe, _, rate = self.world.best_recipe(self.rules(pit), self.root(pit))
        return recipe, float(rate)

    def boil(self, pit, recipe, rng) -> Pots:
        root = np.array([self.root(p) for p in pit]) + self.c.batch * rng.standard_normal((len(pit), 4))
        food = np.empty(len(pit))
        for p in np.unique(pit) if self.null else [pit[0]]:
            rows = pit == p if self.null else np.ones(len(pit), bool)
            food[rows] = self.rules(int(p)).cook(root[rows].astype("f4"), recipe[rows])
        luck = np.exp(self.c.luck * rng.standard_normal(len(pit)) - self.c.luck**2 / 2)
        return Pots(pit, recipe, food * luck)


def live(valley: Valley, habit: str) -> tuple[Pots, dict]:
    """One village. ``habit`` says who copies whom; everything else is the prototype."""
    world, agents = valley.world, valley.agents
    if valley.null:  # a pit's own treatments: give the world the pit of each root it treats
        place = world.Craft(valley.seed, valley.c)
        common = place.ph

        class Local:
            rows = None

            def __getattr__(self, key):
                return getattr(common, key)

            def apply(self, x, codes):
                out = np.empty_like(x)
                for p in np.unique(self.rows):
                    here = self.rows == p
                    out[here] = valley.rules(int(p)).apply(x[here], codes[here])
                return out

        place.ph = Local()
    else:
        place = world.Craft(valley.seed, valley.c)
    habits = {"loners": {}, "watchers": {"pwatch": 0.1, "ywatch": 0.5},
              "eager": {"eps": 0.5}}
    if habit == "rich":
        people = agents.CopyRich(place, valley.seed)
    else:
        people = agents.Learner(place, valley.seed, **habits[habit])
    eaten, best, lived = [], 0.0, 0
    for _ in range(TICKS):
        best += max(valley.oracle(int(p))[1] for p in place.pit_id)
        kind, arg, note = people.act()
        if valley.null:
            place.ph.rows = place.hold[place.alive & (place.busy == 0) & (kind == world.WORK)
                                       & (place.hold >= 0) & (place.nw < world.L)]
        news, born = place.step(kind, arg, note)
        people.after(news, born)
        lived += int(place.alive.sum())
        eaten += [(e[4], e[5], e[6]) for e in news if e[1] == "ate"]
    pots = Pots(np.array([e[0] for e in eaten]), np.array([e[1] for e in eaten]),
                np.array([e[2] for e in eaten]))
    facts = {"food": pots.food.sum() / valley.c.N / best, "alive": lived / TICKS / valley.c.N,
             "eaten": len(pots.food), "deaths": int(place.deaths), "pits_of_run": len(np.unique(pots.pit))}
    return pots, facts


def equal_shares(runs: list[Pots], total: int) -> dict[int, int]:
    """The same pots per pit for all: as many as the poorest village has there, scaled down."""
    common = set.intersection(*(set(run.pit.tolist()) for run in runs))
    least = {p: min(int((run.pit == p).sum()) for run in runs) for p in sorted(common)}
    scale = min(1.0, total / sum(least.values()))
    return {p: int(round(n * scale)) for p, n in least.items() if round(n * scale) > 0}


def draw(run: Pots, share: dict[int, int], rng) -> Pots:
    return run.pick(np.concatenate([rng.choice(np.flatnonzero(run.pit == p), n, replace=False)
                                    for p, n in share.items()]))


# --- four corners at equal promised food ------------------------------------------------


@lru_cache(maxsize=4)
def all_recipes(codes: int, steps: int = 5) -> np.ndarray:
    out = [np.full((1, steps), -1)]
    for n in range(1, steps + 1):
        grid = np.stack(np.meshgrid(*[np.arange(codes)] * n, indexing="ij"), -1).reshape(-1, n)
        out.append(np.pad(grid, ((0, 0), (0, steps - n)), constant_values=-1))
    return np.concatenate(out)


def promises(valley: Valley, pit: int, table: np.ndarray) -> np.ndarray:
    out = []
    for part in np.array_split(table, 8):
        out.append(valley.rules(pit).cook(np.broadcast_to(valley.root(pit), (len(part), 4)), part))
    return np.log(np.concatenate(out))


def replaced(valley: Valley, village: Pots, rng) -> dict[str, Pots]:
    """The village's pots with every recipe replaced by one that promises the same food there.

    ``far``: any such recipe with as many steps. ``near``: the closest such recipes.
    ``repeated``: cooked as often as the original. ``once``: every pot another recipe.
    """
    table = all_recipes(valley.world.NA)
    steps = (table >= 0).sum(1)
    out = {name: village.recipe.copy() for name in ("far_repeated", "near_once", "far_once")}
    for pit in np.unique(village.pit):
        rows = np.flatnonzero(village.pit == pit)
        promise = promises(valley, int(pit), table)
        kinds, which = np.unique(village.recipe[rows], axis=0, return_inverse=True)
        which = which.ravel()
        used = {name: np.zeros(len(table), bool) for name in out}
        for k in rng.permutation(len(kinds)):
            here = rows[which == k]
            own = np.log(float(valley.rules(int(pit)).cook(valley.root(pit)[None], kinds[k][None])[0]))
            off = np.abs(promise - own)
            pool = np.flatnonzero((off < 0.1) & (steps == (kinds[k] >= 0).sum()))
            for name in out:
                free = pool[~used[name][pool]]
                need = 1 if name == "far_repeated" else len(here)
                if len(free) < need:  # near the very best there are few equals: allow other lengths
                    order = np.argsort(off + 1e3 * used[name], kind="stable")
                    free = order[: max(need, 1)]
                if name == "near_once":
                    a, b = table[free], kinds[k]
                    apart = (2.0 * (a // 2 != b // 2) + (a != b)).sum(1) + 1e-3 * rng.random(len(free))
                    chosen = free[np.argsort(apart)[:need]]
                else:
                    chosen = rng.choice(free, need, replace=False)
                used[name][chosen] = True
                out[name][here] = table[chosen]
    return {name: valley.boil(village.pit, recipe, rng) for name, recipe in out.items()}


def random_set(valley: Valley, like: Pots, rng) -> Pots:
    tidy, codes = valley.agents.tidy, valley.world.NA
    recipe = np.array([tidy(rng.integers(0, codes, rng.integers(0, 6))) for _ in like.pit])
    return valley.boil(like.pit, recipe, rng)


# --- instrument A: told the form, an ensemble and then a descent --------------------------


class Reader:
    """Starts from many random valleys, moves all of them towards the pots (an ensemble
    smoother, which needs no slopes), then walks downhill from the best members."""

    def __init__(self, valley: Valley, seed: int) -> None:
        w, c = valley.world, valley.c
        self.w, self.c, self.valley = w, c, valley
        self.K, self.rng = w.K, np.random.default_rng([seed, 77])
        self.size = 13 * w.K
        self.mean = np.concatenate([w.B0.ravel(), w.B1.ravel(), w.G0.ravel(), w.H0]).astype(float)
        self.sd = np.concatenate([np.full(12 * w.K, 0.7 * c.phys), np.full(w.K, 0.5 * c.phys)])
        middle = c.raw * np.array([1.3, -1.1, 0.9, -0.8])
        gain = c.spread**2 / (c.spread**2 + c.see**2)
        self.root_sd = np.array([(gain * c.see**2) ** 0.5] * 2 + [c.spread] * 2)
        self.guess = lambda look: np.concatenate([middle[:2] + gain * (look - middle[:2]), middle[2:]])
        corner = self.rng.standard_normal((2, 4))
        self.batch = torch.tensor(np.concatenate([corner, -corner]) * c.batch)

    def forward(self, b, b2, g, h, x, code):
        """Log food. Everything is given per step: b (..., steps, 4), x (..., 4)."""
        c = self.c
        for j in range(5):
            dose = torch.where(code[..., j] >= 0, torch.where(code[..., j] % 2 == 0, 0.6, 1.3), 0.0)
            unit = g[..., j, :] / g[..., j, :].norm(dim=-1, keepdim=True)
            open_ = torch.sigmoid(c.beta * ((unit * x).sum(-1) - h[..., j]))[..., None]
            x = x + dose[..., None] * (open_ * b[..., j, :] + (1 - open_) * b2[..., j, :])
        return torch.log(c.base + (1 + (x * x).sum(-1) / c.width**2) ** -2)

    def split(self, rules: torch.Tensor):
        k = self.K
        one, two, three = (rules[..., i * 4 * k:(i + 1) * 4 * k].reshape(*rules.shape[:-1], k, 4)
                           for i in range(3))
        return one, two, three, rules[..., 12 * k:]

    def many(self, rules: np.ndarray, roots: np.ndarray, recipe: np.ndarray, chunk: int = 200):
        """Log food for (members, numbers), roots (members, rows, 4), recipes (rows, 5)."""
        code = torch.tensor(recipe)
        k = code.clamp(min=0) // 2
        out = []
        for a in range(0, len(rules), chunk):
            b, b2, g, h = self.split(torch.tensor(rules[a:a + chunk], dtype=torch.float32))
            x = torch.tensor(roots[a:a + chunk], dtype=torch.float32)
            out.append(self.forward(b[:, k], b2[:, k], g[:, k], h[:, k], x, code).numpy())
        return np.concatenate(out).astype(float)

    def gather(self, pots: Pots):
        self.pits, where = np.unique(pots.pit, return_inverse=True)
        table, inverse, self.count = np.unique(np.column_stack([where.ravel(), pots.recipe]), axis=0,
                                               return_inverse=True, return_counts=True)
        inverse = inverse.ravel()
        self.where, self.recipe = table[:, 0], table[:, 1:]
        value = np.log(pots.food) + self.c.luck**2 / 2
        self.value = np.bincount(inverse, value) / self.count
        self.noise = (self.c.luck**2 + 0.1**2) / self.count + 0.02**2
        looks = np.array([self.guess(self.valley.look(p)) for p in self.pits])
        self.centre = np.concatenate([self.mean, looks.ravel()])
        self.width = np.concatenate([self.sd, np.tile(self.root_sd, len(self.pits))])

    def slopes(self, point: np.ndarray):
        """Expected log food of every row and its slope along all numbers."""
        n, count = len(self.recipe), len(self.batch)
        code = torch.tensor(self.recipe)
        k = code.clamp(min=0) // 2
        parts = [z[k].clone().requires_grad_() for z in self.split(torch.tensor(point[: self.size]))]
        root = torch.tensor(point[self.size:].reshape(-1, 4)[self.where]).requires_grad_()
        wide = [z[None].expand(count, *z.shape) for z in parts]
        food = self.forward(*wide, root[None] + self.batch[:, None], code[None].expand(count, n, 5)).mean(0)
        food.sum().backward()
        slope, rows = np.zeros((n, len(point))), np.arange(n)
        for j in range(5):
            kind = k[:, j].numpy()
            for i in range(3):
                for d in range(4):
                    slope[rows, (i * self.K + kind) * 4 + d] += parts[i].grad[:, j, d].numpy()
            slope[rows, 12 * self.K + kind] += parts[3].grad[:, j].numpy()
        for d in range(4):
            slope[rows, self.size + self.where * 4 + d] = root.grad[:, d].numpy()
        return food.detach().numpy(), slope

    def misfit(self, point: np.ndarray) -> float:
        code = torch.tensor(self.recipe)
        k = code.clamp(min=0) // 2
        with torch.no_grad():
            parts = [z[k][None] for z in self.split(torch.tensor(point[: self.size]))]
            root = torch.tensor(point[self.size:].reshape(-1, 4)[self.where])
            food = self.forward(*parts, root[None] + self.batch[:, None], code[None]).mean(0).numpy()
        return float(((food - self.value) ** 2 / self.noise).sum()
                     + (((point - self.centre) / self.width) ** 2).sum()) / 2

    def walk(self, point: np.ndarray, steps: int = 40, share: float = 1.0):
        """Downhill. ``share`` below 1 lets only a part of the evidence speak."""
        if share < 1:
            full, self.noise = self.noise, self.noise / share
            point, _ = self.walk(point, steps)
            self.noise = full
            return point, self.misfit(point)
        damp, now = 0.1, self.misfit(point)
        for _ in range(steps):
            food, slope = self.slopes(point)
            weighted = slope / self.noise[:, None]
            info = slope.T @ weighted + np.diag(self.width**-2.0)
            pull = weighted.T @ (food - self.value) + (point - self.centre) / self.width**2
            before = now
            while damp < 1e7:
                trial = point - np.linalg.solve(info + damp * np.diag(np.diag(info)), pull)
                value = self.misfit(trial)
                if value < now:
                    point, now, damp = trial, value, damp / 5
                    break
                damp *= 4
            if before - now < 0.02:
                break
        return point, now

    def ensemble(self, members: int, heats=(0.003, 0.01, 0.03, 0.1, 0.25, 0.607)) -> np.ndarray:
        cloud = self.centre + self.width * self.rng.standard_normal((members, len(self.centre)))
        for share in heats:  # the shares of the evidence add up to one
            roots = cloud[:, self.size:].reshape(members, -1, 4)[:, self.where]
            said = self.many(cloud[:, : self.size], roots, self.recipe)
            noise = self.noise / share
            a, y = cloud - cloud.mean(0), (said - said.mean(0)) / noise**0.5
            miss = (self.value + noise**0.5 * self.rng.standard_normal(said.shape) - said) / noise**0.5
            inner = y @ y.T + (members - 1) * np.eye(members)
            cloud = cloud + (np.linalg.solve(inner, y @ miss.T)).T @ a
        return cloud

    def read(self, pots: Pots, walks: int = 6, members: int = 600, draws: int = 32,
             trades: int = 12):
        """Draws from what the pots leave possible, and the misfit of every walk."""
        self.gather(pots)
        cloud = self.ensemble(members)
        order = np.argsort([self.misfit(z) for z in cloud])
        begin = [cloud.mean(0), *cloud[order[: walks - 1]]]
        ends = sorted((self.walk(self.walk(z, 6, 0.1)[0]) for z in begin), key=lambda z: z[1])
        for i in range(trades):
            ends = sorted([*ends, self.trade(ends, i % self.K)], key=lambda z: z[1])
        return self.around(ends, draws), np.array([z[1] for z in ends])

    def trade(self, ends, k: int):
        """The best account, with one treatment believed as in a random valley, worked out again."""
        point = ends[0][0].copy()
        mine = np.concatenate([np.arange(4) + (i * self.K + k) * 4 for i in range(3)]
                              + [[12 * self.K + k]])
        point[mine] = self.centre[mine] + self.width[mine] * self.rng.standard_normal(len(mine))
        return self.walk(self.walk(point, 6, 0.1)[0])

    def around(self, ends, draws: int) -> np.ndarray:
        found, weight, covers = [], [], []
        for point, value in ends:
            if value > ends[0][1] + 12 or any(abs(value - v) < 0.05 for _, v in found):
                continue
            _, slope = self.slopes(point)
            info = slope.T @ (slope / self.noise[:, None]) + np.diag(self.width**-2.0)
            cover = np.linalg.cholesky(info)
            found.append((point, value))
            covers.append(cover)
            weight.append(-value - np.log(np.diag(cover)).sum())
        weight = np.exp(np.array(weight) - max(weight))
        out = [found[0][0]]
        for i in self.rng.choice(len(found), draws - 1, p=weight / weight.sum()):
            out.append(found[i][0] + np.linalg.solve(covers[i].T, self.rng.standard_normal(len(out[0]))))
        return np.array(out)[:, : self.size]

    @staticmethod
    def truth_of(valley: Valley) -> np.ndarray:
        p = valley.physics
        return np.concatenate([p.B.ravel(), p.B2.ravel(), p.G.ravel(), p.H]).astype(float)

    def truth(self) -> np.ndarray:
        return np.concatenate([self.truth_of(self.valley),
                               *[self.valley.root(q) for q in self.pits]]).astype(float)


# --- the exam -------------------------------------------------------------------------------


def dreamt(valley: Valley, rules: np.ndarray):
    """A valley as somebody imagines it, in the prototype's own clothes."""
    k, ph = valley.world.K, valley.world.Physics.__new__(valley.world.Physics)
    ph.c = valley.c
    g = rules[8 * k:12 * k].reshape(k, 4)
    ph.B, ph.B2 = rules[: 4 * k].reshape(k, 4).astype("f4"), rules[4 * k:8 * k].reshape(k, 4).astype("f4")
    ph.G = (g / np.linalg.norm(g, axis=1, keepdims=True)).astype("f4")
    ph.H = rules[12 * k:].astype("f4")
    return ph


def true_rate(valley: Valley, pit: int, recipes: np.ndarray) -> np.ndarray:
    noise = valley.c.batch * np.random.default_rng(1).standard_normal((48, 1, 4))
    root = (valley.root(pit) + noise).astype("f4")
    food = valley.rules(pit).cook(np.broadcast_to(root, (48, len(recipes), 4)),
                                  np.broadcast_to(recipes, (48, *recipes.shape))).mean(0)
    return food / (valley.c.t_gather + 1 + (recipes >= 0).sum(1))


def opening(reader: Reader, cloud: np.ndarray) -> float:
    """Food at unseen pits, as a share of the oracle's, of a reader who holds ``cloud``."""
    valley, rng, out = reader.valley, np.random.default_rng([reader.valley.seed, 88]), []
    for pit in range(UNSEEN, UNSEEN + EXAM):
        guess = reader.guess(valley.look(pit))
        roots = guess + reader.root_sd * rng.standard_normal((len(cloud), 4))
        pool = np.unique(np.concatenate([
            valley.world.best_recipe(dreamt(valley, cloud[i]), x.astype("f4"), top=30, draws=8, ranked=True)[:60]
            for i, x in ((0, guess), (1, roots[1]))]), axis=0)
        hoped = np.exp(reader.many(cloud, np.repeat(roots[:, None], len(pool), 1), pool)).mean(0)
        pick = pool[(hoped / (valley.c.t_gather + 1 + (pool >= 0).sum(1))).argmax()]
        out.append(true_rate(valley, pit, pick[None])[0] / valley.oracle(pit)[1])
    return float(np.mean(out))


# --- instrument B: not told the form, exact, nothing to search ---------------------------------


class Neighbours:
    """A Gaussian process over recipes and looks. Its answer is a formula: nothing can fail to
    be found. The three lengths were chosen by likelihood on tuning valleys, all sets pooled."""

    reach, near, bag = 0.5, 8.0, 1.5

    def __init__(self, valley: Valley) -> None:
        self.valley = valley

    def _shape(self, recipe: np.ndarray):
        k, n = self.valley.world.K, len(recipe)
        dose = np.where(recipe >= 0, np.where(recipe % 2 == 0, 0.6, 1.3), 0.0)
        place = np.zeros((n, 5, k))
        rows, cols = np.nonzero(recipe >= 0)
        place[rows, cols, recipe[rows, cols] // 2] = dose[rows, cols]
        return place.reshape(n, -1), place.sum(1)

    def _alike(self, one, two):
        def far(a, b):
            return np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 0)
        look = np.exp(-far(one[2], two[2]) / (2 * self.reach**2))
        return (0.3 + 0.7 * look) * (0.5 * np.exp(-far(one[0], two[0]) / (2 * self.near))
                                     + 0.5 * np.exp(-far(one[1], two[1]) / (2 * self.bag**2)))

    def read(self, pots: Pots) -> None:
        table, inverse, count = np.unique(np.column_stack([pots.pit, pots.recipe]), axis=0,
                                          return_inverse=True, return_counts=True)
        mean = np.bincount(inverse.ravel(), np.sqrt(pots.food)) / count
        self.known = table[:, 1:]
        looks = {int(p): self.valley.look(p) for p in np.unique(table[:, 0])}
        self.seen = (*self._shape(self.known), np.array([looks[int(p)] for p in table[:, 0]]))
        noise = ((self.valley.c.luck / 2) ** 2 * np.maximum(mean, 0.1) ** 2 + 0.05**2) / count + 0.02**2
        self.scale, self.middle = 0.06, 0.25  # spread and level of the root of food before any pot
        cover = self.scale * self._alike(self.seen, self.seen) + np.diag(noise)
        self.factor = np.linalg.cholesky(cover)
        inner = np.linalg.solve(self.factor, mean - self.middle)
        self.weight = np.linalg.solve(self.factor.T, inner)
        self.likelihood = float(-(inner**2).sum() / 2 - np.log(np.diag(self.factor)).sum())

    def hope(self, recipe: np.ndarray, look: np.ndarray) -> np.ndarray:
        shown = (*self._shape(recipe), np.repeat(look[None], len(recipe), 0))
        root = self.middle + self.scale * self._alike(shown, self.seen) @ self.weight
        return np.maximum(root, 0) ** 2 / (self.valley.c.t_gather + 1 + (recipe >= 0).sum(1))

    def opening(self) -> float:
        valley, rng, out = self.valley, np.random.default_rng([self.valley.seed, 89]), []
        mutate, tidy, codes = valley.agents.mutate, valley.agents.tidy, valley.world.NA
        for pit in range(UNSEEN, UNSEEN + EXAM):
            look = valley.look(pit)
            fresh = [tidy(rng.integers(0, codes, rng.integers(1, 6))) for _ in range(600)]
            pool = np.unique(np.concatenate([fresh, np.unique(self.known, axis=0)]), axis=0)
            for _ in range(2):
                top = pool[np.argsort(-self.hope(pool, look))[:30]]
                pool = np.concatenate([top, [mutate(z, rng) for z in top for _ in range(8)]])
            pick = pool[self.hope(pool, look).argmax()]
            out.append(true_rate(valley, pit, pick[None])[0] / valley.oracle(pit)[1])
        return float(np.mean(out))


# --- coverage that knows what treatments do in general, but not one result ---------------------


def still_open(reader: Reader, pots: Pots, menus, members: int = 1200) -> dict[str, float]:
    """How much these pots would settle about good recipes at new pits, before tasting any.

    Random valleys of the known kind say how strongly every pot goes together with every recipe
    of a menu. The best straight-line guess then has a known error. In the linear garden the
    same formula is exact. Returned: nats per new pot that were open before and are open after.
    """
    reader.gather(pots)
    rng = np.random.default_rng([reader.valley.seed, 90])
    cloud = reader.centre + reader.width * rng.standard_normal((members, len(reader.centre)))
    rules, roots = cloud[:, : reader.size], cloud[:, reader.size:].reshape(members, -1, 4)
    seen = reader.many(rules, roots[:, reader.where], reader.recipe)
    seen = (seen - seen.mean(0)) / reader.noise**0.5
    inner = np.linalg.inv(seen @ seen.T / (members - 1) + np.eye(members))
    before, after = [], []
    for look, menu in menus:
        new = reader.guess(look) + reader.root_sd * rng.standard_normal((members, 1, 4))
        said = reader.many(rules, np.repeat(new, len(menu), 1), menu)
        said = (said - said.mean(0)) / (members - 1) ** 0.5
        for out, spread in ((before, (said**2).sum(0)), (after, (said * (inner @ said)).sum(0))):
            out.append(np.log1p(spread / reader.c.luck**2).mean() / 2)
    return {"open_before": float(np.mean(before)), "open_after": float(np.mean(after))}


def counts(pots: Pots) -> dict[str, float]:
    """Counts anybody can make: distinct pots, evenness, and how far apart the recipes are."""
    names = np.column_stack([pots.pit, pots.recipe])
    many = np.unique(names, axis=0, return_counts=True)[1]
    share = many / many.sum()
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(pots.pit), (2, 4000))
    one, two = pots.recipe[a], pots.recipe[b]
    return {"distinct": len(many), "effective": float(np.exp(-(share * np.log(share)).sum())),
            "apart": float((one // 2 != two // 2).sum(1).mean()), "success": float(pots.food.mean()),
            "pots": len(pots.pit), "pits": len(np.unique(pots.pit))}


# --- one valley -----------------------------------------------------------------------------


def study(valley: Valley, pots: Pots, seed: int, menus=None, truth: bool = True) -> dict:
    reader = Reader(valley, seed)
    cloud, ends = reader.read(pots, trades=12 if truth else 6)
    out = counts(pots) | {"told_form": opening(reader, cloud)}
    if truth and not valley.null:  # how good is the search, and what is there to be found?
        point, value = reader.walk(reader.truth())
        out["above_truth"] = float(ends[0] - value)
        out["from_truth"] = opening(reader, reader.around([(point, value)], 32))
    free = Neighbours(valley)
    free.read(pots)
    out["not_told"] = free.opening()
    if menus:
        out |= still_open(reader, pots, menus)
    return out


def one_valley(name: str, seed: int) -> dict[str, dict]:
    valley, rng = Valley(name, seed), np.random.default_rng([seed, 91])
    main, long = name == "craft", name == "long"
    runs, facts = {}, {}
    for habit in ("loners", "watchers", *(("rich",) if main or long else ())):
        runs[habit], facts[habit] = live(valley, habit)
    share = equal_shares([runs["loners"], runs["watchers"]], EQUAL)
    sets = {habit: draw(runs[habit], share, rng) for habit in ("loners", "watchers")}
    corners = replaced(valley, sets["watchers"], rng)
    sets |= corners if main else {k: corners[k] for k in ("far_repeated", "far_once")[long:]}
    if main or valley.null:
        sets["random"] = random_set(valley, sets["watchers"], rng)
    blank = Reader(valley, seed)
    imagined = blank.mean + blank.sd * rng.standard_normal((32, blank.size))
    menus = None
    if main or long:
        share = equal_shares([runs["loners"], runs["rich"]], EQUAL)
        sets |= {f"{habit}_beside_rich" if habit == "loners" else habit: draw(runs[habit], share, rng)
                 for habit in ("loners", "rich")}
    if main:
        menus = []
        for pit in range(UNSEEN, UNSEEN + EXAM):  # recipes that are good in some imagined valley
            guess = blank.guess(valley.look(pit)).astype("f4")
            menus.append((valley.look(pit), np.array([
                valley.world.best_recipe(dreamt(valley, z), guess, top=2, draws=2)[0] for z in imagined])))
    out = {arm: study(valley, pots, seed, menus) for arm, pots in sets.items()}
    if main:
        few = np.sort(rng.permutation(len(sets["watchers"].pit))[:FEW])  # the same pits for all
        for arm in ("loners", "watchers", "far_repeated", "far_once"):
            order = np.argsort(sets[arm].pit, kind="stable")
            out[f"{arm}_few"] = study(valley, sets[arm].pick(order[few]), seed, menus)
        out |= {f"{habit}_whole": study(valley, runs[habit], seed, menus, truth=False) for habit in runs}
    for habit, found in facts.items():
        out[habit] |= found
    out["no_pots"] = {"told_form": opening(blank, imagined)}
    if not valley.null:
        exact = Reader.truth_of(valley)
        out["told_rules"] = {"told_form": opening(blank, np.repeat(exact[None], 32, 0))}
    return out


def run(folder: Path, name: str, first: int, last: int) -> None:
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    for seed in range(first, last):
        path, begun = folder / f"{name}-{seed}.json", time.process_time()
        if path.exists():
            continue
        found = {"world": name, "seed": seed, "arms": one_valley(name, seed)}
        found["cpu_seconds"] = round(time.process_time() - begun, 1)
        path.with_suffix(".part").write_text(json.dumps(found, default=float), "utf-8")
        path.with_suffix(".part").replace(path)
        print(name, seed, found["cpu_seconds"], flush=True)



# --- the linear garden, by calculation ---------------------------------------------------------


def garden_answer(looks: np.ndarray, squares: np.ndarray, prior, own: float, noise: float,
                  rng, draws: int = 300) -> tuple[float, float]:
    """Expected knowledge and nats open, from the design alone.

    ``looks`` (pits, 8) and ``squares`` (pits, 12, 12), the sum of recipe times recipe per pit,
    are all that a design is in a linear world. True rules, noise and new pits are drawn at
    random; no pot is cooked.
    """
    sight, kinds = prior.shape
    info = sum(np.kron(np.outer(c, c), r) for c, r in zip(looks, squares)) / noise**2
    cover = np.linalg.inv(info + np.eye(sight * kinds) / own)
    real = own**0.5 * rng.standard_normal((draws, sight * kinds))
    root = np.linalg.cholesky(info + 1e-9 * np.eye(len(info)))
    told = (real @ info + rng.standard_normal(real.shape) @ root.T) @ cover
    new = rng.standard_normal((100, sight))
    true, held = (new @ (prior + z.reshape(draws, sight, kinds)) for z in (real, told))
    eaten = (true * np.where(held >= 0, 1, -1)).sum() / np.abs(true).sum()
    # one more pot of a random recipe at a new pit
    menu = np.einsum("ps,rk->prsk", new[:20], rng.choice([-1, 1], (40, kinds))).reshape(800, -1)
    open_ = np.log1p(np.einsum("in,nm,im->i", menu, cover, menu) / noise**2).mean() / 2
    return float(eaten), float(open_)


def garden_review(valleys: int = 48) -> dict:
    """Designs from the author's garden villages, on fresh valleys; the arithmetic is ours."""
    from kronos_lab.experiments.price_of_copying import garden

    table, out = garden.spell(np.arange(1 << garden.TREATMENTS)), {}
    for seed in range(FIRST_FRESH, FIRST_FRESH + valleys):
        valley, rng = garden.Valley(seed, garden.Garden()), np.random.default_rng([seed, 92])
        runs = {"loners": garden.live(valley, 0.0), "watchers": garden.live(valley, 1.0)}
        share = equal_shares(list(runs.values()), EQUAL)
        rows = {k: np.concatenate([rng.choice(np.flatnonzero(r.pit == p), n, replace=False)
                                   for p, n in share.items()]) for k, r in runs.items()}
        pit = runs["watchers"].pit[rows["watchers"]]
        sets = {k: r.recipe[rows[k]] for k, r in runs.items()}
        sets["random"] = rng.choice([-1, 1], sets["watchers"].shape)
        sets |= {k: sets["watchers"].copy() for k in ("far_repeated", "near_once", "far_once")}
        for p in share:
            here = np.flatnonzero(pit == p)
            promise = table @ valley.effects(p)
            kinds, which = np.unique(sets["watchers"][here], axis=0, return_inverse=True)
            used = {k: np.zeros(len(table)) for k in ("far_repeated", "near_once", "far_once")}
            for k in rng.permutation(len(kinds)):
                mine = here[which.ravel() == k]
                off = np.abs(promise - kinds[k] @ valley.effects(p))
                for name, taken in used.items():
                    need = 1 if name == "far_repeated" else len(mine)
                    order = np.argsort(off + 1e6 * taken, kind="stable")[: max(4 * need, 20)]
                    if name == "near_once":
                        chosen = order[np.argsort((table[order] != kinds[k]).sum(1), kind="stable")[:need]]
                    else:
                        chosen = rng.choice(order[: max(need, 20)], need, replace=False)
                    taken[chosen] = 1
                    sets[name][mine] = table[chosen]
        looks = np.array([valley.look(p) for p in share])
        food = np.array([valley.effects(p) for p in share])
        level = {p: i for i, p in enumerate(share)}
        at = np.array([level[p] for p in pit])
        for name, recipe in sets.items():
            its = np.repeat(list(share), list(share.values())) if name == "loners" else pit
            squares = np.array([recipe[its == p].T @ recipe[its == p] for p in share], float)
            known, open_ = garden_answer(looks, squares, garden.EVERYWHERE, garden.OWN, 6.0,
                                         np.random.default_rng([seed, 93]))
            pots = Pots(its, recipe, (food[at] * recipe).sum(1))
            tasted = garden.lesson(valley, garden.boil(valley, its, recipe, rng))
            found = {"by_design": known, "open": open_, "tasted": tasted["knowledge"],
                     "distinct": counts(pots)["distinct"], "success": float(pots.food.mean())}
            for key, value in found.items():
                out.setdefault(name, {}).setdefault(key, []).append(value)
    return out


# --- does the author's forecast test coverage at all? --------------------------------------------


def rivals() -> dict:
    """The frozen claim once more, with forecasts that hold no coverage or never saw the pair."""
    here = Path(__file__).parent
    tuning = json.loads((here / "tuning.json").read_text("utf-8"))["craft"]
    arms = json.loads((here / "result.json").read_text("utf-8"))["arms"]
    names = ("copiers_0", "copiers_25", "copiers_50", "copiers_75", "copiers_100", "copy_anybody",
             "random", "narrow_random", "changed", "varied_good")
    gain = np.subtract(arms["varied_good"]["knowledge"], arms["copiers_100"]["knowledge"])
    frozen = np.subtract(arms["varied_good"]["beyond_coverage"], arms["copiers_100"]["beyond_coverage"])
    before = float(np.mean([v["varied_good"]["knowledge"] - v["copiers_100"]["knowledge"] for v in tuning]))
    said = gain - frozen  # what the frozen rule forecasts in every valley
    out = {"cost of sameness": gain, "left by the frozen rule": frozen,
           "left by the tuning mean alone": gain - before}

    def fitted(leave: tuple[str, ...], columns) -> np.ndarray:
        x, y = [], []
        for valley in tuning:
            some = [valley[a] for a in names if a not in leave]
            a, b = np.array([s["coverage"] for s in some])[:, columns], np.array([s["knowledge"] for s in some])
            x.append(a - a.mean(0))
            y.append(b - b.mean())
        x, y = np.concatenate(x), np.concatenate(y)
        scale = np.maximum(x.std(0), 1e-6)
        z = x / scale
        return np.linalg.solve(z.T @ z + np.eye(len(scale)), z.T @ y) / scale

    # the coverage of a set is not kept valley by valley in the result, but its mean is known
    known = {a: np.array([v[a]["coverage"] for v in tuning]).mean(0) for a in names}
    step = known["varied_good"] - known["copiers_100"]
    for leave in ((), ("varied_good",), ("varied_good", "changed"), ("varied_good", "copiers_100")):
        for label, columns in (("seven counts", list(range(7))), ("distinct pots", [1])):
            word = f"left by {label}, " + (f"fitted without {' and '.join(leave)}" if leave else "all arms")
            out[word] = gain - float(fitted(leave, columns) @ step[columns])
    return {k: interval(v) for k, v in out.items()} | {
        "spread of the frozen forecast between valleys": float(said.std(ddof=1)),
        "correlation of frozen forecast and gain": float(np.corrcoef(said, gain)[0, 1])}


# --- the summary -----------------------------------------------------------------------------------


def interval(values) -> list[float]:
    values = np.asarray(values, float)
    half = student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / len(values) ** 0.5
    return [round(float(z), 4) for z in (values.mean(), values.mean() - half, values.mean() + half)] + [len(values)]


CONTRASTS = (
    ("copying buys food", "food", "watchers", "loners"),
    ("imitation buys food", "food", "rich", "loners"),
    ("copying costs", "*", "loners", "watchers"),
    ("imitation costs", "*", "loners_beside_rich", "rich"),
    ("sameness costs", "*", "far_once", "watchers"),
    ("repeating costs, far recipes", "*", "far_once", "far_repeated"),
    ("repeating costs, near recipes", "*", "near_once", "watchers"),
    ("closeness costs, repeated", "*", "far_repeated", "watchers"),
    ("closeness costs, once", "*", "far_once", "near_once"),
    ("random minus copiers", "*", "random", "watchers"),
    ("300 pots: copying costs", "*", "loners_few", "watchers_few"),
    ("300 pots: sameness costs", "*", "far_once_few", "watchers_few"),
    ("300 pots: repeating costs", "*", "far_once_few", "far_repeated_few"),
    ("equal time: copying costs", "*", "loners_whole", "watchers_whole"),
    ("equal time: imitation costs", "*", "loners_whole", "rich_whole"),
)
MEASURES = ("told_form", "from_truth", "not_told", "open_after")


ONE_NUMBER = ("distinct", "effective", "apart", "success", "open_after")


def one_number(arms: list[dict], reader: str) -> dict:
    """How well one count, by one straight line, orders the sets of a valley (looked at afterwards).

    ``valleys``: share of the differences inside a valley explained, on valleys left out.
    ``means``: correlation of the count with knowledge over the averages of the sets.
    """
    names, out = [a for a in arms[0] if "open_after" in arms[0][a]], {}
    y = np.array([[valley[a][reader] for a in names] for valley in arms])
    y = y - y.mean(1, keepdims=True)
    for count in ONE_NUMBER:
        x = np.array([[valley[a][count] for a in names] for valley in arms], float)
        x = np.log(x) if count in ("distinct", "effective") else x
        x = x - x.mean(1, keepdims=True)
        up, down = (x * y).sum(1), (x * x).sum(1)
        said = x * ((up.sum() - up) / (down.sum() - down))[:, None]
        out[count] = {"valleys": round(1 - float(((y - said) ** 2).sum() / (y**2).sum()), 3),
                      "means": round(float(np.corrcoef(x.mean(0), y.mean(0))[0, 1]), 3),
                      "slope": round(float(up.sum() / down.sum()), 4)}
    return out


def table(runs: list[dict]) -> dict:
    out: dict = {}
    for name in sorted({run["world"] for run in runs}):
        arms = [run["arms"] for run in runs if run["world"] == name]
        means = {arm: {k: round(float(np.mean([a[arm][k] for a in arms])), 3) for k in arms[0][arm]}
                 for arm in arms[0]}
        found = {}
        for label, metric, more, less in CONTRASTS:
            for key in MEASURES if metric == "*" else (metric,):
                if more in arms[0] and less in arms[0] and key in arms[0][more] and key in arms[0][less]:
                    found[f"{label}: {key}"] = interval([a[more][key] - a[less][key] for a in arms])
        if "no_pots" in arms[0]:
            for arm in ("loners", "watchers", "far_once", "random"):
                if arm in arms[0]:
                    found[f"gain from pots, {arm}"] = interval(
                        [a[arm]["told_form"] - a["no_pots"]["told_form"] for a in arms])
        out[name] = {"valleys": len(arms), "means": means, "contrasts": found}
        if name == "craft":
            out[name]["one number"] = {key: one_number(arms, key) for key in ("told_form", "not_told")}
    return out


CHANGED = ("soft", "sharp", "quiet", "loud", "five", "eight", "quick", "slow")


def pooled(runs: list[dict]) -> dict:
    """The changed worlds together. They share valley seeds, so each seed counts once."""
    out = {}
    for label, more, less in (("copying costs", "loners", "watchers"), ("sameness costs", "far_once", "watchers"),
                              ("repeating costs, far recipes", "far_once", "far_repeated")):
        for key in ("told_form", "from_truth", "not_told"):
            by_seed: dict[int, list[float]] = {}
            for run in runs:
                if run["world"] in CHANGED:
                    by_seed.setdefault(run["seed"], []).append(run["arms"][more][key] - run["arms"][less][key])
            out[f"{label}: {key}"] = interval([np.mean(v) for v in by_seed.values()])
    return out


def count_on_new_pairs(runs: list[dict]) -> dict:
    """The author's frozen rule "distinct pots", asked about pairs of sets it was not fitted on."""
    frozen = json.loads((Path(__file__).parent / "forecast.json").read_text("utf-8"))
    weight = frozen["rules"]["craft"]["distinct"]["weights"][0]
    arms, out = [run["arms"] for run in runs if run["world"] in ("craft", "long")], {}
    for label, more, less in (("imitation costs", "loners_beside_rich", "rich"),
                              ("sameness costs", "far_once", "watchers")):
        gain = np.array([a[more]["told_form"] - a[less]["told_form"] for a in arms])
        said = weight * np.array([np.log(a[more]["distinct"] / a[less]["distinct"]) for a in arms])
        out[label] = {"found": interval(gain), "forecast": interval(said), "left": interval(gain - said)}
    return out


def author_again(folder: Path) -> dict:
    """The author's own code on fresh valleys (pieces made by ``pieces.py``)."""
    from kronos_lab.experiments.price_of_copying.arms import frozen
    from kronos_lab.experiments.price_of_copying.forecast import explains, predict

    valleys = [json.loads(p.read_text("utf-8"))["arms"] for p in sorted(folder.glob("craft-*.json"))]
    rule = frozen()["rules"]["craft"]["coverage"]

    def gain(more: str, less: str, key: str) -> list[float]:
        return interval([v[more][key] - v[less][key] for v in valleys])

    rest = [v["varied_good"]["knowledge"] - v["copiers_100"]["knowledge"]
            - predict(rule, explains("coverage", v["varied_good"]))
            + predict(rule, explains("coverage", v["copiers_100"])) for v in valleys]
    return {"food": gain("copiers_100", "copiers_0", "food"),
            "copying costs": gain("copiers_0", "copiers_100", "knowledge"),
            "sameness costs": gain("varied_good", "copiers_100", "knowledge"),
            "left by the forecast": interval(rest),
            "nats, no copiers minus all": gain("copiers_0", "copiers_100", "doubt_near")}


def garden_table(found: dict) -> dict:
    pairs = (("copying costs", "loners", "watchers"), ("sameness costs", "far_once", "watchers"),
             ("repeating costs, far recipes", "far_once", "far_repeated"),
             ("repeating costs, near recipes", "near_once", "watchers"),
             ("closeness costs, repeated", "far_repeated", "watchers"),
             ("closeness costs, once", "far_once", "near_once"))
    return {"means": {a: {k: round(float(np.mean(v)), 4) for k, v in m.items()} for a, m in found.items()},
            "contrasts": {f"{label}: {key}": interval(np.subtract(found[a][key], found[b][key]))
                          for label, a, b in pairs for key in ("by_design", "tasted", "open")}}


if __name__ == "__main__":
    here = Path(__file__).parent
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif sys.argv[1] == "gather":  # one file with every valley, kept in git
        with (here / "review_runs.jsonl").open("w", encoding="utf-8") as handle:
            for path in sorted(Path(sys.argv[2]).glob("*.json")):
                one = json.loads(path.read_text("utf-8"))
                one["arms"] = {a: {k: round(v, 5) for k, v in r.items()} for a, r in one["arms"].items()}
                handle.write(json.dumps(one) + "\n")
    else:  # report FOLDER: the folder holds the author's pieces on fresh valleys
        runs = [json.loads(line) for line in (here / "review_runs.jsonl").read_text("utf-8").splitlines()]
        report = {"valleys": table(runs), "changed worlds together": pooled(runs),
                  "distinct pots on new pairs": count_on_new_pairs(runs), "rivals of the forecast": rivals(),
                  "author's code, fresh valleys": author_again(Path(sys.argv[2])),
                  "garden": garden_table(garden_review())}
        (here / "review.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
