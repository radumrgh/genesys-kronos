"""A closed village where knowledge starts at zero, is paid for with deaths and lives in talk.

Nobody hands out facts. An effect becomes known when somebody eats the thing and is
surprised, or is found dead beside it. What is known survives only as stories in finite,
forgetful heads. Agents differ between arms in one respect: where beliefs come from.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import torch

from .mechanism import translate
from .world import N_SLOT, WIDTH, World, generator

DEADLY, SICKENING, POOR, RICH = range(4)
GAIN = torch.tensor([0.0, -1.0, 1.0, 2.5])


@dataclass(frozen=True)
class Rules:
    """The same for every arm.

    One offer a day makes refusing food costly. With three, even perfect writing lost to
    "never touch a thing with a tale", so that world cannot tell codes apart; it is
    still measured, as ``PLENTY``.
    """

    agents: int = 32
    species: int = 96
    nights: int = 240
    generation: int = 60  # nights between two updates of the shared memory
    witnesses: int = 6  # stories one head can hold about one thing
    offers: int = 1  # things met per day
    talk: float = 0.2  # chance per day and thing that a neighbour's story is heard
    bystanders: int = 3  # people who find a body
    max_age: int = 80
    full: float = 8.0
    hungry: float = 6.0
    active_cost: float = 1.0
    rest_cost: float = 0.5
    gather: float = 0.5  # safe, but not enough to live on


PLENTY = Rules(offers=3)


class Script:
    """Everything that luck decides, drawn once per seed and replayed in every arm."""

    def __init__(self, world: World, rules: Rules) -> None:
        gen = generator(world.seed, 12)
        t, n, r = rules.nights, rules.agents, rules
        self.look, self.values = world.sample(r.species, gen)
        self.offer_species = torch.randint(0, r.species, (t, n, r.offers), generator=gen)
        self.offer_part = torch.randint(0, N_SLOT, (t, n, r.offers), generator=gen)
        self.partner = torch.randint(0, n, (t, n), generator=gen)
        self.finders = torch.randint(0, n, (t, n, r.bystanders), generator=gen)
        self.parent = torch.randint(0, n, (t, n), generator=gen)
        self.talks = torch.rand((t, n, r.species), generator=gen) < r.talk
        self.first_ages = torch.randint(0, r.max_age, (n,), generator=gen)


class Village:
    """``source`` is "stories", "nothing" (the plain eat, rest and gather controller) or
    "taboo" (never touch a thing about which any tale exists, whatever the tale says).
    Under taboo only effects up to ``dread`` are worth a tale."""

    def __init__(
        self,
        world: World,
        codecs: Sequence,
        rules: Rules = Rules(),
        source: str = "stories",
        refresh: int = 0,
        translated: bool = True,
        dread: int = SICKENING,
    ) -> None:
        self.rules, self.source, self.refresh, self.translated = rules, source, refresh, translated
        self.codecs, self.codec, self.dread = codecs, codecs[0], dread
        self.script = Script(world, rules)
        self.noise = generator(world.seed, 13)
        n, r = rules.agents, rules
        self.held = torch.zeros(n, r.species, r.witnesses, WIDTH)
        self.has = torch.zeros(n, r.species, r.witnesses, dtype=torch.bool)
        self.age = self.script.first_ages.clone()
        self.energy = torch.full((n,), r.full)
        self.deaths = self.poisoned = self.starved = 0

    @cached_property
    def everyone(self) -> torch.Tensor:
        return torch.arange(self.rules.agents)

    def belief(self, who: torch.Tensor, thing: torch.Tensor) -> torch.Tensor:
        """All six effects of a thing, as this head reads its own stories tonight."""
        look = self.script.look[thing]
        believed = self.codec.assume(look)
        told = self.has[who, thing].any(-1)
        if self.source == "nothing" or not told.any():
            return believed
        if self.source == "taboo":
            return torch.where(told[:, None], DEADLY, believed)
        who, thing = who[told], thing[told]
        believed = believed.clone()
        believed[told] = self.codec.hear(look[told], self.held[who, thing], self.has[who, thing])
        return believed

    def retell(self, thing: torch.Tensor, stories: torch.Tensor) -> torch.Tensor:
        return self.codec.retell(self.script.look[thing], stories, self.noise)

    def tell_first_hand(self, who, thing, part, value) -> None:
        """A witness corrects its belief about one part and retells the whole thing."""
        believed = self.belief(who, thing) if self.source == "stories" else self.codec.assume(
            self.script.look[thing]
        )
        believed = believed.clone()
        believed[torch.arange(len(who)), part] = value
        self.held[who, thing] = self.codec.speak(self.script.look[thing], believed)[:, None]
        self.has[who, thing] = True

    def day(self, t: int) -> torch.Tensor:
        """Rest if well fed, else eat the best-looking offer, else gather. Returns who died."""
        r, s = self.rules, self.script
        things, parts = s.offer_species[t], s.offer_part[t]
        who = self.everyone[:, None].expand_as(things)
        belief = self.belief(who.reshape(-1), things.reshape(-1))
        worth = belief[torch.arange(len(belief)), parts.reshape(-1)].view_as(things)
        best = worth.argmax(-1)
        rows = self.everyone
        thing, part, expected = things[rows, best], parts[rows, best], worth[rows, best]
        eats = (self.energy < r.hungry) & (expected >= POOR)
        rests = self.energy >= r.hungry
        truth = s.values[thing, part]
        self.energy -= torch.where(rests, r.rest_cost, r.active_cost)
        self.energy += torch.where(eats, GAIN[truth], torch.where(rests, 0.0, r.gather))
        self.energy.clamp_(max=r.full)
        killed = eats & (truth == DEADLY)
        if self.source != "nothing":
            learns = eats & ~killed & (truth != expected)
            if self.source == "taboo":
                learns &= truth <= self.dread
            dead = killed.nonzero()[:, 0]
            finders = s.finders[t, dead]
            teller = torch.cat([rows[learns], finders.reshape(-1)])
            about = torch.cat([rows[learns], dead.repeat_interleave(r.bystanders)])
            if len(teller):
                self.tell_first_hand(teller, thing[about], part[about], truth[about])
        self.poisoned += int(killed.sum())
        return killed

    def evening(self, t: int) -> None:
        """Hear one neighbour: each story heard is one more retelling and fills a free place."""
        partner = self.script.partner[t]
        who, thing = (self.script.talks[t] & self.has[partner].any(-1)).nonzero(as_tuple=True)
        if not len(who):
            return
        source = partner[who]
        roll = torch.rand((2, len(who), self.rules.witnesses), generator=self.noise)
        pick = (roll[0] * self.has[source, thing]).argmax(-1)
        place = (roll[1] + ~self.has[who, thing]).argmax(-1)
        heard = self.retell(thing, self.held[source, thing, pick])
        self.held[who, thing, place] = heard
        self.has[who, thing, place] = True

    def night(self) -> None:
        """Every story in every head passes once through the shared memory."""
        who, thing, place = self.has.nonzero(as_tuple=True)
        if len(who):
            self.held[who, thing, place] = self.retell(thing, self.held[who, thing, place])

    def bury_and_raise(self, t: int, killed: torch.Tensor) -> None:
        self.age += 1
        starved = ~killed & (self.energy <= 0)
        gone = killed | starved | (self.age >= self.rules.max_age)
        self.starved += int(starved.sum())
        self.deaths += int(gone.sum())
        alive = (~gone).nonzero()[:, 0]
        for child in gone.nonzero()[:, 0].tolist():
            self.held[child], self.has[child] = 0.0, False
            self.age[child], self.energy[child] = 0, self.rules.full
            if len(alive):
                parent = alive[self.script.parent[t, child] % len(alive)]
                thing, place = self.has[parent].nonzero(as_tuple=True)
                if len(thing):
                    self.held[child, thing, place] = self.retell(
                        thing, self.held[parent, thing, place]
                    )
                    self.has[child, thing, place] = True

    def rewrite(self, new) -> None:
        """Every head reads its own canon and tells it again in the words of ``new``."""
        who, thing = self.has.any(-1).nonzero(as_tuple=True)
        if len(who):
            self.held[who, thing] = translate(
                self.codec, new, self.script.look[thing], self.held[who, thing], self.has[who, thing]
            )
            self.has[who, thing] = True

    def run(self) -> dict[str, float]:
        r = self.rules
        speaks = self.source == "stories"
        for t in range(r.nights):
            generation = min(t // r.generation, len(self.codecs) - 1)
            if self.codecs[generation] is not self.codec:
                if speaks and self.translated:
                    self.rewrite(self.codecs[generation])
                self.codec = self.codecs[generation]
            elif speaks and self.refresh and t % self.refresh == 0:
                self.rewrite(self.codec)
            killed = self.day(t)
            self.evening(t)
            self.night()
            self.bury_and_raise(t, killed)
        lived = r.agents * r.nights
        return {
            "life": lived / max(self.deaths, 1),
            "poisoned": 1000 * self.poisoned / lived,
            "starved": 1000 * self.starved / lived,
        }
