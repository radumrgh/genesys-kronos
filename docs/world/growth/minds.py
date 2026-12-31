"""The prototype's minds with their frozen settings. Nothing is retuned.

One rule is added for all alike: what a pit promises is multiplied by the visible size of its roots.
One change is in speed only: people who share one memory also share one look at it per tick."""
import os

import numpy as np

from frozen import COPY, agents, arms
from world import L

agents.Eyes.OK.add("size")


def _weigh_pits(cls):
    """For the minds that rank the open pits in pick()."""

    class Weighing(cls):
        def pick(self, i):
            if self.pooled and getattr(self, "_looked_at", None) == self.w.t:
                return self._seen
            size = self.w.size
            best = [(rate * size[pit], pit, recipe) for rate, pit, recipe in super().pick(i)]
            best.sort(key=lambda choice: -choice[0])
            self._looked_at, self._seen = self.w.t, best
            return best

    Weighing.__name__ = cls.__name__
    return Weighing


class Rule(agents.Rule):
    def decide(self, i):
        known = [agents.inst(look) for look in self.w.look]
        promise = [self.rate(y, agents.nstep(recipe)) * size for (recipe, y), size in zip(known, self.w.size)]
        pit = int(np.argmax(promise))
        return self.make(pit, known[pit][0])


class Imitator(arms.Imitator):
    def v(self, slot):
        here = np.flatnonzero(self.w.pit_id == slot[0])
        size = self.w.size[here[0]] if len(here) else self.w.size.mean()
        return super().v(slot) * size


class Oracle(agents.Oracle):
    def decide(self, i):
        best = [self.get(i, pit) for pit in self.w.pit_id]
        pit = int(np.argmax([b[-1] * size for b, size in zip(best, self.w.size)]))
        return self.make(pit, best[pit][:L].astype(int))

    def close(self):
        """Several processes may finish the same valley at once, so the cache is replaced in one move."""
        if self.new:
            os.makedirs(COPY / "cache", exist_ok=True)
            partial = f"{self.f}.{os.getpid()}.npz"
            np.savez(partial, **self.b)
            os.replace(partial, self.f)


class Steward(Oracle):
    """Knows everything, like the oracle, but digs where the ground is rested before it joins a crowd.

    The oracle does what is best for one person. That leaves the ground of poorer pits idle while the best are crowded."""

    def decide(self, i):
        best = [self.get(i, pit) for pit in self.w.pit_id]
        promise = np.array([b[-1] * size for b, size in zip(best, self.w.size)])
        rested = self.w.size > 0.9
        pit = int(np.argmax(np.where(rested, promise, 0) if rested.any() else promise))
        return self.make(pit, best[pit][:L].astype(int))


class ToldPhysics(arms.ToldPhysics):
    def decide(self, i):
        world = self.w
        plans = [self.plan(int(pit), None) for pit in world.pit_id]
        time = world.c.t_gather + 1
        promise = [food[0] / (time + agents.nstep(recipes[0])) * size for (recipes, food), size in zip(plans, world.size)]
        pit, choice = int(np.argmax(promise)), 0
        if self.pits_learned and self.g.random() < self.eps:
            pit = pit if self.g.random() < 0.6 else int(self.g.integers(world.c.S))
            choice = int(self.g.integers(len(plans[pit][0])))
        return self.make(pit, plans[pit][0][choice])


_REPLACED = {agents.Rule: Rule, agents.Oracle: Oracle, arms.Imitator: Imitator, arms.ToldPhysics: ToldPhysics}
_LEFT_OUT = {"copy_rich"}  # reads hidden state, and copies a pit without weighing it


def _fit(cls):
    if cls in _REPLACED:
        return _REPLACED[cls]
    return _weigh_pits(cls) if issubclass(cls, agents.Learner) else cls


MINDS = {name: (_fit(cls), kwargs) for name, (cls, kwargs) in arms.ARMS.items() if name not in _LEFT_OUT}
MINDS["steward"] = (Steward, {})


def make(name, valley, seed):
    cls, kwargs = MINDS[name]
    return cls(valley, seed, **dict(kwargs))
