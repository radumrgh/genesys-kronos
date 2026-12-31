"""Learners that are not told the form of the hidden process, one that is told part of it, and
one that is told all of it.

Each is fitted to a ``Heap`` (what was cooked from which look, how often, and what it gave) and
then says for any look what each of the 271,453 recipes would give. All are ensembles, so that
they also say where they are unsure. What each one is told without being asked:

``features``   Nothing about steps. It gets counts a careful table keeper would make: which
               treatment stands at which place, which follows which, amounts, their products
               with the look. Told: which features may matter.
``recurrent``  A gated net that reads the look, then one treatment after another. Told: a pot
               has a condition that treatments change in turn, and the same treatment on the same
               condition does the same at any step.
``regimes``    Several linear regressions on the counts above and a soft choice between them.
               Told: there are regimes, and within one everything adds up.
``neighbours`` A Gaussian process: recipes that share treatments, order and amounts, at pits that
               look alike, give alike. Told: likeness, nothing about steps.
``small_state`` HINTED. The condition is four numbers, two of them start as the look, and a
               stronger dose pushes further in the same direction. Food depends on the final
               condition in a way it must find out.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from torch.nn.functional import silu, softmax

from kronos_lab.experiments.principles import recipes
from kronos_lab.experiments.principles.adapter import prototype
from kronos_lab.experiments.principles.valley import Heap

DOSE = (0.6, 1.3)
TREATMENTS = recipes.MOVES // 2
torch.set_num_threads(1)


# --- what every net shares -------------------------------------------------------


class Scale:
    """Food is learned as its square root or its logarithm, centred and scaled."""

    def __init__(self, heap: Heap, name: str):
        self.log = name == "log"
        seen = heap.log_food if self.log else np.sqrt(heap.food)
        weight = heap.count / heap.count.sum()
        self.centre = float(weight @ seen)
        self.width = float(np.sqrt(weight @ (seen - self.centre) ** 2) + 0.05)
        self.target = (seen - self.centre) / self.width
        # one pot's luck is 0.2 in the logarithm, so 0.1 * sqrt(food) in the square root
        luck = 0.2 if self.log else 0.1 * np.sqrt(heap.food)
        self.noise = luck / self.width

    def food(self, out: torch.Tensor) -> torch.Tensor:
        seen = out * self.width + self.centre
        return seen.clamp(-3.7, 0.1).exp() if self.log else seen.clamp(0.15, 1.05) ** 2


def weights(heap: Heap, scale: Scale, doubt: float) -> np.ndarray:
    """Rows eaten often count more, up to a limit: ``doubt`` is an error that never averages out."""
    weight = 1 / (scale.noise**2 / heap.count + doubt**2)
    return weight / weight.mean()


def layer(members: int, inputs: int, outputs: int, gain: float = 1.0) -> torch.Tensor:
    return (torch.randn(members, inputs, outputs) * gain / inputs**0.5).requires_grad_()


def descend(loss, parameters: list, steps: int, rate: float, decay: float) -> None:
    optimiser = torch.optim.AdamW(parameters, lr=rate, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, eta_min=rate / 20)
    for _ in range(steps):
        optimiser.zero_grad()
        loss().backward()
        torch.nn.utils.clip_grad_norm_(parameters, 10.0)
        optimiser.step()
        schedule.step()


class Net:
    """An ensemble fitted by gradient descent. Subclasses define ``build`` and ``guess``."""

    def __init__(self, heap: Heap, seed: int, settings: Mapping):
        torch.manual_seed(seed)
        self.s = s = settings
        self.members = s["members"]
        self.scale = Scale(heap, s["scale"])
        self.middle = heap.look.mean(0)
        look = torch.tensor(heap.look - self.middle, dtype=torch.float32)
        target = torch.tensor(self.scale.target, dtype=torch.float32)
        weight = torch.tensor(weights(heap, self.scale, s["doubt"]), dtype=torch.float32)
        self.pits = int(heap.pit.max()) + 1
        self.build(heap)
        rows = len(target)

        def loss():
            pick = torch.randint(rows, (self.members, min(s["batch"], rows)))
            near = look[pick] + s["blur"] * torch.randn(*pick.shape, 2)
            error = (self.guess(near, pick) - target[pick]) ** 2
            return (weight[pick] * error).mean(1).sum() + self.penalty()

        descend(loss, self.parameters, s["steps"], s["rate"], s["decay"])
        for parameter in self.parameters:
            parameter.requires_grad_(False)
        self.settle(look, target, weight)

    def settle(self, look, target, weight) -> None:
        """Keeps the ``keep`` members that explain the lesson best, if the settings ask for it."""
        keep = self.s.get("keep", self.members)
        if keep < self.members:
            with torch.no_grad():
                every = torch.arange(len(target)).expand(self.members, -1)
                error = (weight * (self.guess(look[every], every) - target) ** 2).mean(1)
            best = error.argsort()[:keep]
            for name, value in vars(self).items():
                if isinstance(value, torch.Tensor) and any(value is p for p in self.parameters):
                    setattr(self, name, value[best])
            if hasattr(self, "bias"):
                self.bias = [b[best] for b in self.bias]
            self.members = keep

    def penalty(self) -> torch.Tensor | float:
        return 0.0

    def promises(self, look: np.ndarray, rows: np.ndarray) -> torch.Tensor:
        """Food by (member, recipe) at a pit with this look."""
        near = torch.tensor(look - self.middle, dtype=torch.float32)
        with torch.no_grad():
            return self.scale.food(self.ask(near, rows))


# --- counts and amounts ----------------------------------------------------------


@lru_cache(maxsize=1)
def counts() -> torch.Tensor:
    """Features of every recipe that do not depend on the look."""
    table = recipes.table()
    rows = np.arange(len(table))
    places = recipes.STEPS * recipes.MOVES
    out = np.zeros((len(table), places + TREATMENTS**2 + 2 * TREATMENTS + 2), np.float32)
    amount = np.zeros((len(table), TREATMENTS), np.float32)
    for j in range(recipes.STEPS):
        some = table[:, j] >= 0
        move = table[some, j]
        out[rows[some], j * recipes.MOVES + move] = 1
        amount[rows[some], move // 2] += np.take(DOSE, move % 2)
        if j:
            out[rows[some], places + table[some, j - 1] // 2 * TREATMENTS + move // 2] += 1
    after = places + TREATMENTS**2
    out[:, after:after + TREATMENTS] = amount * 0.5
    out[:, after + TREATMENTS:after + 2 * TREATMENTS] = amount**2 * 0.2
    out[:, -2] = amount.sum(1) * 0.3
    out[:, -1] = 1
    return torch.tensor(out)


def with_look(plain: torch.Tensor, look: torch.Tensor) -> torch.Tensor:
    """Adds the look and its products with every amount."""
    start = recipes.STEPS * recipes.MOVES + TREATMENTS**2
    amount = plain[..., start:start + TREATMENTS]
    look = look.expand(*plain.shape[:-1], 2)
    return torch.cat([plain, look, amount * look[..., :1], amount * look[..., 1:]], -1)


FEATURES = recipes.STEPS * recipes.MOVES + TREATMENTS**2 + 4 * TREATMENTS + 4


class Features(Net):
    def build(self, heap):
        m, wide = self.members, self.s["width"]
        self.plain = counts()[torch.tensor(recipes.number(heap.recipe))]
        self.first, self.second = layer(m, FEATURES, wide, 2.0), layer(m, wide, wide, 1.4)
        self.last = layer(m, wide, 1)
        self.bias = [torch.zeros(m, 1, n, requires_grad=True) for n in (wide, wide, 1)]
        self.parameters = [self.first, self.second, self.last, *self.bias]

    def out(self, seen):
        a, b, c = self.bias
        hidden = silu(torch.baddbmm(a, seen, self.first))
        hidden = silu(torch.baddbmm(b, hidden, self.second))
        return torch.baddbmm(c, hidden, self.last)[..., 0]

    def guess(self, look, pick):
        return self.out(with_look(self.plain[pick], look))

    def ask(self, look, rows):
        return torch.cat([self.out(seen.expand(self.members, -1, -1))
                          for seen in with_look(counts()[rows], look).split(40_000)], 1)


class Regimes(Features):
    """Linear in every regime. Which regime holds is itself a linear guess from the counts."""

    def build(self, heap):
        m, kinds = self.members, self.s["kinds"]
        self.plain = counts()[torch.tensor(recipes.number(heap.recipe))]
        self.value, self.choice = layer(m, FEATURES, kinds, 0.5), layer(m, FEATURES, kinds, 1.0)
        self.parameters = [self.value, self.choice]

    def out(self, seen):
        share = softmax(torch.bmm(seen, self.choice), -1)
        return (share * torch.bmm(seen, self.value)).sum(-1)


# --- a state carried from step to step -------------------------------------------


class Stepwise(Net):
    """Subclasses define ``start`` (look -> state), ``step`` (state, move -> state), ``end``."""

    def build(self, heap):
        self.recipe = torch.tensor(heap.recipe)
        self.pit = torch.tensor(heap.pit)
        self.construct()

    def guess(self, look, pick):
        state, steps = self.start(look, self.pit[pick]), self.recipe[pick]
        for j in range(recipes.STEPS):
            move = steps[..., j]
            state = torch.where((move >= 0)[..., None], self.step(state, move.clamp(min=0)), state)
        return self.end(state)

    def ask(self, look, rows):
        if getattr(self, "rows", None) is not rows:
            self.rows, self.paths = rows, recipes.Paths(rows)
        level = self.start(look.expand(self.members, 1, 2), None)
        outs = [self.end(level)]
        for parent, move in self.paths.levels:
            parts = []
            for some, moves in zip(torch.tensor(parent).split(8_000),
                                   torch.tensor(move).split(8_000), strict=True):
                parts.append(self.step(level[:, some], moves.expand(self.members, -1)))
            level = torch.cat(parts, 1) if parts else level[:, :0]
            outs.append(self.end(level))
        return torch.cat(outs, 1)[:, self.paths.place]


class Recurrent(Stepwise):
    """A gated recurrent net. ``own`` lets every pit it learned from differ from its look."""

    def construct(self):
        m, wide = self.members, self.s["width"]
        self.enter = layer(m, 2, wide, 1.0)
        self.begin = torch.zeros(m, 1, wide, requires_grad=True)
        self.own = torch.zeros(m, self.pits, wide, requires_grad=True)
        self.mix = layer(m, wide, 3 * wide)  # state -> update gate, reset gate, proposal
        self.token = (torch.randn(m, recipes.MOVES, 3 * wide) * 0.5).requires_grad_()
        self.read, self.last = layer(m, wide, wide, 1.4), layer(m, wide, 1)
        self.bias = [torch.zeros(m, 1, n, requires_grad=True) for n in (wide, 1)]
        self.parameters = [self.enter, self.begin, self.own, self.mix, self.token, self.read,
                           self.last, *self.bias]

    def penalty(self):
        return self.s["own"] * (self.own**2).sum(-1).mean(1).sum()

    def start(self, look, pit):
        state = torch.baddbmm(self.begin, look, self.enter)
        if pit is not None:
            state = state + torch.gather(self.own, 1, pit[..., None].expand(*pit.shape, state.shape[-1]))
        return torch.tanh(state)

    def step(self, state, move):
        wide = state.shape[-1]
        token = torch.gather(self.token, 1, move[..., None].expand(*move.shape, 3 * wide))
        gates = torch.baddbmm(token[..., :2 * wide], state, self.mix[..., :2 * wide])
        keep, reset = torch.sigmoid(gates).split(wide, -1)
        fresh = torch.bmm(reset * state, self.mix[..., 2 * wide:])
        fresh = torch.tanh(fresh + token[..., 2 * wide:])
        return keep * state + (1 - keep) * fresh

    def end(self, state):
        hidden = silu(torch.baddbmm(self.bias[0], state, self.read))
        return torch.baddbmm(self.bias[1], hidden, self.last)[..., 0]


class SmallState(Stepwise):
    """HINTED: four numbers, pushes that grow with the dose and change smoothly with the state."""

    SIZE = 4

    def construct(self):
        m, wide, size = self.members, self.s["width"], self.SIZE
        self.rest = torch.zeros(m, 1, size, requires_grad=True)
        self.own = torch.zeros(m, self.pits, size, requires_grad=True)
        self.push = (torch.randn(m, TREATMENTS, size) * 0.7).requires_grad_()
        self.feel = (torch.randn(m, TREATMENTS, size, wide)).requires_grad_()
        self.turn = (torch.randn(m, TREATMENTS, wide)).requires_grad_()
        self.act = (torch.randn(m, TREATMENTS, wide, size) * 0.5 / wide**0.5).requires_grad_()
        self.read, self.last = layer(m, size, 32, 1.4), layer(m, 32, 1)
        self.bias = [(torch.randn(m, 1, 32) * 0.5).requires_grad_(),
                     torch.zeros(m, 1, 1, requires_grad=True)]
        self.parameters = [self.rest, self.own, self.push, self.feel, self.turn, self.act,
                           self.read, self.last, *self.bias]

    def penalty(self):
        return self.s["own"] * (self.own**2).sum(-1).mean(1).sum()

    def start(self, look, pit):
        state = torch.cat([look, torch.zeros_like(look)], -1) + self.rest
        if pit is not None:
            state = state + torch.gather(self.own, 1, pit[..., None].expand(*pit.shape, self.SIZE))
        return state

    def step(self, state, move):
        kind, member = move // 2, torch.arange(self.members)[:, None]
        dose = torch.tensor(DOSE)[move % 2][..., None]
        felt = torch.einsum("mbs,mbsw->mbw", state, self.feel[member, kind])
        felt = torch.tanh(felt + self.turn[member, kind])
        moved = torch.einsum("mbw,mbws->mbs", felt, self.act[member, kind])
        return state + dose * (self.push[member, kind] + moved)

    end = Recurrent.end


class FormOnly(Stepwise):
    """TOLD THE FORM: the exact equations with every number unknown. A reference, not a rival.

    The prototype's own fitter is told more: the average valley, how far valleys stray from it,
    and where pits lie. The gap between the two is what those numbers are worth.
    """

    SIZE = 4

    def construct(self):
        m, size = self.members, self.SIZE
        config = prototype().config
        self.width, self.sharp, self.floor = config.width, config.beta, config.base
        self.rest = torch.randn(m, 1, size).requires_grad_()
        self.own = torch.zeros(m, self.pits, size, requires_grad=True)
        self.push = torch.randn(m, TREATMENTS, size).requires_grad_()
        self.other = torch.randn(m, TREATMENTS, size).requires_grad_()
        self.line = torch.randn(m, TREATMENTS, size).requires_grad_()
        self.edge = torch.zeros(m, TREATMENTS, requires_grad=True)
        self.parameters = [self.rest, self.own, self.push, self.other, self.line, self.edge]

    def penalty(self):
        near = (self.push**2).mean((1, 2)) + (self.other**2).mean((1, 2)) + (self.rest**2).mean((1, 2))
        return self.s["own"] * (self.own**2).sum(-1).mean(1).sum() + 0.01 * near.sum()

    def start(self, look, pit):
        middle = torch.tensor([*self.middle, 0.0, 0.0], dtype=torch.float32)
        state = torch.cat([look, torch.zeros_like(look)], -1) + middle + self.rest * self.rest.new_tensor(
            [0.0, 0.0, 1.0, 1.0])
        if pit is not None:
            state = state + torch.gather(self.own, 1, pit[..., None].expand(*pit.shape, self.SIZE))
        return state

    def step(self, state, move):
        kind, member = move // 2, torch.arange(self.members)[:, None]
        line = self.line / self.line.norm(dim=-1, keepdim=True)
        side = (line[member, kind] * state).sum(-1) - self.edge[member, kind]
        gate = torch.sigmoid(self.sharp * side)[..., None]
        moved = gate * self.push[member, kind] + (1 - gate) * self.other[member, kind]
        return state + torch.tensor(DOSE)[move % 2][..., None] * moved

    def end(self, state):
        food = self.floor + (1 + (state**2).sum(-1) / self.width**2) ** -2
        seen = food.log() if self.scale.log else food.sqrt()
        return (seen - self.scale.centre) / self.scale.width


# --- likeness --------------------------------------------------------------------


class Neighbours:
    """Exact Gaussian process on the counts, times likeness of look, with fixed scales.

    Nothing is fitted but the posterior. ``near`` is how different two recipes may be and still
    speak for each other, ``sight`` the same for looks, ``apart`` the share of what a pot says
    that holds at its own pit only.
    """

    def __init__(self, heap: Heap, seed: int, settings: Mapping):
        self.s = s = settings
        self.scale = Scale(heap, s["scale"])
        self.look = heap.look
        self.seen = self._recipe_features(recipes.number(heap.recipe))
        same = heap.pit[:, None] == heap.pit[None]
        prior = self._prior(self.seen, self.seen) * self._sight(heap.look, same)
        noise = self.scale.noise**2 / heap.count + s["doubt"] ** 2
        inverse = cho_solve(cho_factor(prior + np.diag(noise), lower=True), np.eye(len(noise)))
        self.answer = (inverse @ self.scale.target).astype(np.float32)
        self.inverse = inverse.astype(np.float32)
        self.pits = [np.flatnonzero(heap.pit == pit) for pit in range(heap.pit.max() + 1)]

    def _recipe_features(self, rows):
        plain = counts()[rows].numpy()
        places = recipes.STEPS * recipes.MOVES
        size = np.ones(plain.shape[1], np.float32)
        size[places:places + TREATMENTS**2] = self.s["order"]
        size[places + TREATMENTS**2:] = self.s["amount"]
        return plain * size

    def _prior(self, a, b):
        gap = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
        return np.exp(-np.maximum(gap, 0) / (2 * self.s["near"] ** 2))

    def _sight(self, look, same):
        gap = ((np.atleast_2d(look)[:, None] - self.look[None]) ** 2).sum(-1)
        return (1 - self.s["apart"]) * np.exp(-gap / (2 * self.s["sight"] ** 2)) + self.s["apart"] * same

    def _compare(self, rows):
        """What does not depend on the look: likeness to the eaten recipes, summed by pit."""
        alike = np.concatenate([
            self._prior(self._recipe_features(part), self.seen).astype(np.float32)
            for part in np.array_split(rows, max(1, len(rows) // 20_000))])
        self.rows, count = rows, len(self.pits)
        self.mean = np.stack([alike[:, pit] @ self.answer[pit] for pit in self.pits], 1)
        self.known = np.empty((len(rows), count, count), np.float32)
        for p, pit in enumerate(self.pits):
            left = alike[:, pit] @ self.inverse[pit]
            for q, other in enumerate(self.pits):
                self.known[:, p, q] = (left[:, other] * alike[:, other]).sum(1)

    def promises(self, look, rows):
        """An ensemble of two, one doubt above the mean and one below, so that the planner treats
        all learners alike."""
        if getattr(self, "rows", None) is not rows:
            self._compare(rows)
        sight = self._sight(look, 0.0)[0][[pit[0] for pit in self.pits]].astype(np.float32)
        doubt = np.sqrt(np.maximum(1 - np.einsum("rpq,p,q->r", self.known, sight, sight), 0))
        doubt = doubt / 2**0.5  # the standard deviation of two numbers is 2**-0.5 of their gap
        out = self.mean @ sight + np.array([[1], [-1]], np.float32) * doubt
        return self.scale.food(torch.tensor(out.astype(np.float32)))


LEARNERS = {"features": Features, "recurrent": Recurrent, "regimes": Regimes,
            "neighbours": Neighbours, "small_state": SmallState, "form_only": FormOnly}
