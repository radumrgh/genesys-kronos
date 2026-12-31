"""Independent review of the crowded valley. Same command line as run.py, with more minds.

python review_attack.py crowded 13000-13011 tidy_watch out.jsonl

Written and committed before any run of the review. Settings of the frozen design are never changed for a verdict.

1. Fresh seeds 13000-13023 for random, oracle, steward, rule, alone, imitator, watch, hermits; 13000-13011 for net2 and
   told_pooled. Same rules, same lines.
2. Controllers that know nothing more but use the land better. `tidy_X` is X, except that it digs at a pit whose roots
   are nearly full size (0.9, the steward's line) before it joins a crowd. It sees nothing that X does not see.
   If tidy_X gains more than 0.05 over X, the score pays for manners on the land as well as for knowledge.
   If tidy_rule, raw, slots or an imitator tuned on seeds 100-107 passes 0.4, a trivial controller does well.
   If tidy_net2 passes 0.8, G4 fails.
3. Numbers without knowledge: the rule and random with migrants for 200 places. If either comes above half of the watching
   village's score, numbers buy the score. Knowledge at equal numbers: villages kept at 100 people. If watching minus alone
   falls below 0.15 there, the gain from others is mostly head count.
4. Cheats inside a watching village, one place in eight: `idlers` rest while their store is above 1.5, `copycats` never try
   anything of their own. A ratio of children above 1.25 means that cheating pays.
5. feeds, recover, stock, places and founders moved by 30% each way, seeds 13000-13005, G1-G3 and F1-F4; net2 for feeds and stock
   on 13000-13003.
6. One repair of F3, on tuning seeds 100-107: a body burns a quarter less, and the land and the pits are a quarter smaller
   (burn=.0075, feeds=4.5, stock=3375). Lone learners get a third more life out of a root, while crowding still takes the
   surplus of a village that shares. It goes on to seeds 13000-13011 only if it passes G1-G3, F1, F2b, F3 and F4 on the mean.

Added after seeds 12000-12023 and 13000-13011 were seen, and before any run on 13012-13023:
7. Poor valleys. Where the oracle makes less than about 2 food per tick, lone learners live on migrants, in the poorest even
   the oracle does, and `raw` scores up to 1.07 there. So: a valley counts only if its oracle makes at least 2.0 per tick,
   which depends on the valley and not on the mind under test. Prediction for the valleys of 13012-13023 that count: G1, G2
   and G3 pass, at least 90% of the lone village's newcomers are children, and `raw` scores at most 0.1.
8. The score as one ratio of sums over valleys (food above random, over the oracle's food above random) instead of a mean
   of ratios. Prediction for all of 13012-13023: G1, G2 and G3 pass."""
import numpy as np

import minds
import run
from frozen import agents
from world import REST, WATCH

RESTED = 0.9


def tidy(cls):
    """For the minds that rank the open pits in pick(): rested pits first, each group in its old order."""

    class Tidy(cls):
        def pick(self, i):
            size = self.w.size
            return sorted(super().pick(i), key=lambda choice: size[choice[1]] <= RESTED)

    return Tidy


class TidyRule(minds.Rule):
    def decide(self, i):
        known = [agents.inst(look) for look in self.w.look]
        size = self.w.size
        promise = np.array([self.rate(y, agents.nstep(recipe)) for recipe, y in known]) * size
        rested = size > RESTED
        pit = int(np.argmax(np.where(rested, promise, 0) if rested.any() else promise))
        return self.make(pit, known[pit][0])


class Raw(minds.Rule):
    """Eats roots as they are, where they are biggest."""

    def decide(self, i):
        size = self.w.size
        return self.make(int(self.g.choice(np.flatnonzero(size >= size.max() - 0.02))), [])


class Slots(agents.Base):
    """The imitator with one recipe and one number for each open pit instead of one in all. No tables, no statistics."""

    look_round, vary, keep = 0.15, 0.2, 0.8

    def setup(self):
        self.slots = [{} for _ in range(self.w.c.N)]

    def born(self, i, parent):
        self.slots[i] = {}

    def learn(self, news):
        i, how, _, _, pit, recipe, food = news
        recipe, mine = agents.tidy(recipe), self.slots[i]
        rate = self.rate(food, agents.nstep(recipe))
        if pit not in mine:
            mine[pit] = [recipe, rate]
        elif agents.code(recipe) == agents.code(mine[pit][0]):
            mine[pit][1] += 0.3 * (rate - mine[pit][1])
        elif rate > mine[pit][1]:
            mine[pit] = [recipe, self.keep * rate + (1 - self.keep) * mine[pit][1]]

    def decide(self, i):
        world, mine = self.w, self.slots[i]
        if self.g.random() < (self.look_round if mine else 0.9):
            seen = np.flatnonzero(world.alive & np.isin(world.last_src, world.pit_id) & (np.arange(world.c.N) != i))
            if len(seen):
                few = self.g.choice(seen, min(3, len(seen)), replace=False)
                return [(WATCH, int(few[world.e[few].argmax()]))]
        plans = []
        for pit, look, size in zip(world.pit_id, world.look, world.size):
            recipe, food = agents.inst(look)
            plan = mine.get(pit) or [recipe, self.rate(food, agents.nstep(recipe))]
            plans.append((plan[1] * size, plan[0]))
        pit = max(range(len(plans)), key=lambda q: plans[q][0])
        recipe = plans[pit][1]
        return self.make(pit, agents.mutate(recipe, self.g) if self.g.random() < self.vary else recipe)


def one_in_eight(change):
    """A watching village where every eighth place behaves differently."""
    watcher, settings = minds.MINDS["watch"]

    class Mixed(watcher):
        def decide(self, i):
            if i % run.CANNOT_WATCH:
                return super().decide(i)
            return change(self, i, super().decide)

    return Mixed, settings


def idle(mind, i, usual):
    return [(REST, 0)] if mind.w.e[i] > 1.5 else usual(i)


def copycat(mind, i, usual):
    mind.eps, mind.e0 = 0.0, 0.0
    plan = usual(i)
    del mind.eps, mind.e0  # back to the class's own values
    return plan


for name in ("alone", "watch", "net", "net2"):
    cls, settings = minds.MINDS[name]
    minds.MINDS["tidy_" + name] = (tidy(cls), settings)
minds.MINDS["tidy_rule"] = (TidyRule, {})
minds.MINDS["raw"] = (Raw, {})
minds.MINDS["slots"] = (Slots, {})
# Added after the copycats were found to have three times the children of the rest: a village of nothing but copycats.
minds.MINDS["all_copycats"] = (minds.MINDS["watch"][0], dict(minds.MINDS["watch"][1], eps=0.0, e0=0.0))
minds.MINDS["idlers"] = one_in_eight(idle)
minds.MINDS["copycats"] = one_in_eight(copycat)
for pw in (0.05, 0.15, 0.3):
    for eps in (0.05, 0.1, 0.2):
        for sh in (0.5, 0.8):
            minds.MINDS[f"imitator_{pw}_{eps}_{sh}"] = (minds.Imitator, dict(pw=pw, eps=eps, sh=sh))
            minds.MINDS[f"slots_{pw}_{eps}_{sh}"] = (Slots, dict(look_round=pw, vary=eps, keep=sh))

if __name__ == "__main__":
    run.main()
