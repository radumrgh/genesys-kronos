"""The roster: which arms exist, in which world each is judged, and their tuned settings.

Four worlds, one metric each. In every world all arms get the same worlds and the same
view for a seed.
- "known": the schedule inside the horizon is known everywhere. Does contact between
  futures matter, do selves matter, does thickness pay?
- "crowds": as "known", with 6, 12 and 20 bodies. Can the number of selves find itself?
- "hidden": the schedule is on signs that must be read. Does learning help, and does the
  time axis matter to a learner?
- "places": no schedule at all, a fixed rhythm per place, bodies that die.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from statistics import mean, median

import torch

from .controls import Script, ScriptedTeams, reshuffle
from .mechanism import Law, Tissue
from .place import PlaceMemory
from .selves import Budding, BuddingTissue
from .settings import BEST_FIXED, LAWS, RECIPES, RULE, SCRIPTS
from .train import load, make
from .world import Spec, Worlds

CROWDS = (6, 12, 20)
SLOTS = 4  # most selves a budding tissue can have
WIPE_AT = 120  # with a lifespan of 40, every body has been replaced at least twice
REPLICATES = 2  # independently trained weights per learned arm

KNOWN = Spec()
CROWD = Spec(ticks=120)
HIDDEN = Spec(signs="near")
PLACES = Spec(signs="none", periodic=True, gap=(13, 20), lifespan=40, ticks=180)


@dataclass(frozen=True)
class Build:
    """How an arm of the hand-written tissue differs from the full mechanism."""

    strands: int = 2
    contact: str = "future"
    descends: bool = True
    reshuffled: bool = False
    horizon: int = 12
    sweeps: int = 6


KNOWN_BUILDS = {
    "full": Build(),
    "frozen_others": Build(contact="frozen"),
    "otherworld": Build(contact="otherworld"),
    "uncoupled": Build(contact="none"),
    "one_self": Build(strands=1),
    "reshuffled": Build(reshuffled=True),
    "never_descends": Build(descends=False),
    "thin_6": Build(horizon=6, sweeps=12),
    "thick_18": Build(horizon=18, sweeps=4),
}
PLACE_ARMS = ("place", "place_wiped", "place_amnesia", "told_by_the_living", "schedule_given")
HIDDEN_ARMS = ("learned", "learned_frozen", "hand", "flat", "script_hidden", "script_oracle")
ARMS = (*KNOWN_BUILDS, "script_known", "budding", "best_fixed", "two_selves",
        *HIDDEN_ARMS, *PLACE_ARMS)


def even_labels(spec: Spec, strands: int) -> torch.Tensor:
    return torch.arange(spec.mass).expand(spec.worlds, -1) % strands


def run_tissue(build: Build, law: Law, spec: Spec, seed: int) -> Worlds:
    law = replace(law, horizon=build.horizon, sweeps=build.sweeps, quorum=spec.quorum)
    world = Worlds(spec, seed)
    labels = even_labels(spec, build.strands)
    tissue = Tissue(law, spec.worlds, build.strands, spec.size, seed, build.contact,
                    build.descends)
    shuffler = torch.Generator().manual_seed(seed)
    for _ in range(spec.ticks):
        if build.reshuffled:
            labels = reshuffle(labels, shuffler)
        view = world.observe(law.horizon)
        tissue.think(world.bodies(labels, build.strands), view.known + law.prior * view.unknown)
        world.step(tissue.flow_at(world.pos, labels))
        tissue.descend()
    return world


def run_script(script: Script, spec: Spec, seed: int, horizon: int = 12) -> Worlds:
    world = Worlds(spec, seed)
    teams = ScriptedTeams(script, world.pos, spec.size, spec.quorum)
    for _ in range(spec.ticks):
        world.step(teams.act(world.pos, world.observe(horizon)))
    return world


def run_budding(law: Law, rule: Budding, spec: Spec, seed: int) -> tuple[Worlds, float]:
    """Starts from one self. Also returns the mean number of selves in the second half."""
    world = Worlds(spec, seed)
    tissue = BuddingTissue(law, spec.worlds, SLOTS, spec.size, seed, even_labels(spec, 1), rule)
    selves = []
    for _ in range(spec.ticks):
        view = world.observe(law.horizon)
        tissue.imagine(world.bodies(tissue.labels, SLOTS), view.known)
        prob = tissue.flow_at(world.pos, tissue.labels)
        tissue.revise(world.pos)
        world.step(prob)
        tissue.descend()
        selves.append((tissue.counts() > 0).sum(1).float().mean().item())
    return world, mean(selves[spec.ticks // 2 :])


def run_mind(kind: str, law: Law, spec: Spec, seed: int, contact: str = "future",
             rule=None) -> Worlds:
    rule = load(f"{kind}_{seed % REPLICATES}") if rule is None else rule
    world = Worlds(spec, seed)
    labels = even_labels(spec, 2)
    mind = make(kind, law, spec.worlds, 2, spec.size, seed, rule)
    if kind == "tissue":
        mind.contact = contact
    for _ in range(spec.ticks):
        mind.attend(world.bodies(labels, 2), world.observe(law.horizon))
        world.step(mind.flow_at(world.pos, labels))
        mind.descend()
    return world


def run_place(law: Law, spec: Spec, seed: int, wipe: str = "", oral: bool = False,
              wipe_at: int = WIPE_AT) -> Worlds:
    """``wipe`` clears the slow "memory" once, or "all" the place holds. With ``oral`` the memory of a site belongs to
    the living bodies that witnessed an opening there, and dies with the last of them."""
    world = Worlds(spec, seed)
    labels = even_labels(spec, 2)
    tissue = Tissue(law, spec.worlds, 2, spec.size, seed)
    memory = PlaceMemory(spec.worlds, spec.size, law.horizon)
    knows = torch.zeros(spec.worlds, spec.sites, spec.mass, dtype=torch.bool)
    for tick in range(spec.ticks):
        if wipe and tick == wipe_at:
            memory.forget() if wipe == "memory" else memory.amnesia()
        view = world.observe(law.horizon)
        blank = view.sites * (1 - memory.known())
        belief = memory.dream + law.prior * blank[:, None]
        tissue.think(world.bodies(labels, 2), belief, beyond=memory.beyond())
        world.step(tissue.flow_at(world.pos, labels))
        tissue.descend()
        memory.live(world.observe(1))
        if oral:
            knows = (knows | world.witnesses()) & ~world.newborn()[:, None]
            lost = (~knows.any(2)).float()
            memory.forget(world.paint(lost) > 0)
    return world


def _known(arm: str, spec: Spec, seed: int) -> dict[str, float]:
    if arm == "script_known":
        world = run_script(SCRIPTS["known"], spec, seed)
    else:
        world = run_tissue(KNOWN_BUILDS[arm], LAWS[arm], spec, seed)
    return {"harvest": world.harvest().mean().item()}


@lru_cache(maxsize=None)
def _fixed(count: int, law: Law, spec: Spec, seed: int) -> float:
    world = run_tissue(Build(strands=count), law, spec, seed)
    return world.harvest(spec.ticks // 2).mean().item()


def _crowds(arm: str, spec: Spec, seed: int) -> dict[str, float]:
    by_mass, selves = {}, {}
    fixed = {}
    for mass in CROWDS:
        crowd = replace(spec, mass=mass)
        fixed[mass] = _fixed(*BEST_FIXED[mass], crowd, seed)
        if arm == "budding":
            world, selves[mass] = run_budding(LAWS["budding"], RULE, crowd, seed)
            by_mass[mass] = world.harvest(spec.ticks // 2).mean().item()
        elif arm == "best_fixed":
            by_mass[mass] = fixed[mass]
        else:
            by_mass[mass] = _fixed(2, LAWS["two_selves"], crowd, seed)
    result = {f"harvest_{mass}": value for mass, value in by_mass.items()}
    result["harvest_crowds"] = mean(by_mass.values())
    if arm == "budding":
        # the inventor's rule: at most one crowd size may fall behind by more than the margin
        result["gap_to_best_fixed"] = median(by_mass[m] - fixed[m] for m in CROWDS)
        result |= {f"selves_{mass}": value for mass, value in selves.items()}
    return result


def _hidden(arm: str, spec: Spec, seed: int) -> dict[str, float]:
    law = LAWS["hand"]
    if arm == "hand":
        world = run_tissue(Build(), law, spec, seed)
    elif arm == "script_hidden":
        world = run_script(SCRIPTS["hidden"], spec, seed)
    elif arm == "script_oracle":
        world = run_script(SCRIPTS["known"], replace(spec, signs="all"), seed, horizon=39)
    elif arm == "flat":
        world = run_mind("flat", law, spec, seed)
    else:
        contact = "frozen" if arm == "learned_frozen" else "future"
        world = run_mind("tissue", law, spec, seed, contact)
    return {"harvest_hidden": world.harvest().mean().item()}


def _places(arm: str, spec: Spec, seed: int) -> dict[str, float]:
    since = spec.ticks * 2 // 3
    if arm == "schedule_given":
        world = run_tissue(Build(), LAWS["full"], replace(spec, signs="all"), seed)
    else:
        oral = arm == "told_by_the_living"
        wipe = {"place_wiped": "memory", "place_amnesia": "all"}.get(arm, "")
        world = run_place(LAWS["told_by_the_living" if oral else "place"], spec, seed, wipe,
                          oral, wipe_at=since)
    return {"harvest_after_turnover": world.harvest(since).mean().item()}


FAMILIES: Mapping[str, tuple[Callable[[str, Spec, int], dict[str, float]], Spec]] = {
    **{arm: (_known, KNOWN) for arm in (*KNOWN_BUILDS, "script_known")},
    **{arm: (_crowds, CROWD) for arm in ("budding", "best_fixed", "two_selves")},
    **{arm: (_hidden, HIDDEN) for arm in HIDDEN_ARMS},
    **{arm: (_places, PLACES) for arm in PLACE_ARMS},
}


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    measure, spec = FAMILIES[arm]
    if scale == "smoke":
        spec = replace(spec, worlds=2, ticks=spec.ticks // 8)
    with torch.no_grad():
        return measure(arm, spec, seed)


__all__ = ["ARMS", "RECIPES", "run"]
