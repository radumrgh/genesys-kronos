"""Case law: a word is a small table of disputed cases, and nothing else is inherited.

No program and no weight ever leaves a brain. A newborn re-synthesises each word
from its docket. In sleep the village reads its own dockets the way strangers
would, asks the living carriers to rule where a reading goes wrong, and swaps
that case for one the others already imply. Food alone may overrule a precedent.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from . import prior
from .world import (
    INSTRUCTIONS,
    STATES,
    TABLES,
    Body,
    Program,
    Settings,
    World,
    edit,
    goal,
    table,
)

CHILDHOOD = 6000  # program evaluations one newborn may spend
NEURAL_COST = 1500  # what one word costs a neural newborn out of the same budget
NEURAL_SIZE = 2  # room a word takes in a neural brain, in instructions
QUORUM = 5
WITNESSES = 5
WITNESSED = 48  # rulings of a deviant that its witnesses remember
TASTED = 24  # materials on which food judges a deviant
FOOD_GAIN = 0.15
GOOD_ENOUGH = 0.95  # share of its lessons a network must reproduce to keep a word

_KEYS = np.random.default_rng(20101).integers(1, 2**62, STATES, dtype=np.int64) | 1


@dataclass(frozen=True)
class Skill:
    """What one brain made of a word. ``program`` is None in a neural brain."""

    table: np.ndarray
    size: int
    program: Program | None


@dataclass(frozen=True)
class Docket:
    cases: np.ndarray
    rulings: np.ndarray

    def without(self, index: int) -> Docket:
        return Docket(np.delete(self.cases, index), np.delete(self.rulings, index))

    def plus(self, cases: np.ndarray, rulings: np.ndarray) -> Docket:
        return Docket(np.append(self.cases, cases), np.append(self.rulings, rulings))


def synthesise(
    cases: np.ndarray,
    rulings: np.ndarray,
    instructions: Iterable[int],
    budget: int,
    rng: random.Random,
    longest: int = 8,
) -> tuple[Program | None, int]:
    """Shortest program that satisfies every case, found breadth first.

    Programs that agree on all the cases are explored once. The order among equally
    short programs is random, so two readers of an ambiguous docket may differ.
    """
    mix = _KEYS[: len(cases)]
    wanted = (rulings.astype(np.int64) * mix).sum()
    order = list(instructions)
    rng.shuffle(order)
    front = np.asarray(cases, np.int16)[None]
    programs: list[Program] = [()]
    seen = (front.astype(np.int64) * mix).sum(1)
    if seen[0] == wanted:
        return (), 1
    spent = 0
    for _ in range(longest):
        fronts, keys, last = [], [], []
        for step in order:
            grown = TABLES[step][front[: budget - spent]]
            if not len(grown):
                return None, budget
            key = (grown.astype(np.int64) * mix).sum(1)
            hit = np.flatnonzero(key == wanted)
            if len(hit):
                return programs[hit[0]] + (step,), spent + int(hit[0]) + 1
            spent += len(grown)
            fronts.append(grown)
            keys.append(key)
            last.append(step)
        if spent >= budget:
            return None, budget
        key = np.concatenate(keys)
        _, first = np.unique(key, return_index=True)
        first = np.sort(first[~np.isin(key[first], seen)])
        if not len(first):
            break
        width = len(front)
        programs = [programs[i % width] + (last[i // width],) for i in first]
        front = np.concatenate(fronts)[first]
        seen = np.concatenate([seen, key[first]])
    return None, spent


@dataclass(frozen=True)
class Lesson:
    """What a brain made of some cases: a program, or a readout for its own wiring."""

    program: Program | None
    readout: np.ndarray | None
    wiring: int

    def answers(self, states: np.ndarray | slice) -> np.ndarray:
        if self.readout is None:
            return table(self.program)[states]
        return prior.act(self.readout, self.wiring, states)

    def skill(self) -> Skill:
        size = NEURAL_SIZE if self.program is None else max(len(self.program), 1)
        return Skill(self.answers(slice(None)), size, self.program)


def study(
    body: Body,
    cases: np.ndarray,
    rulings: np.ndarray,
    budget: int,
    rng: random.Random,
    room: int = 8,
) -> tuple[Lesson | None, int]:
    """One brain works on one word from cases alone, by search or by network."""
    if body.kind == "symbolic":
        program, spent = synthesise(cases, rulings, body.instructions, budget, rng, room)
        return (None if program is None else Lesson(program, None, body.wiring)), spent
    if budget < NEURAL_COST or room < NEURAL_SIZE:
        return None, 0
    lesson = Lesson(None, prior.study(cases, rulings, body.wiring), body.wiring)
    if (lesson.answers(cases) == rulings).mean() < GOOD_ENOUGH:
        return None, NEURAL_COST
    return lesson, NEURAL_COST


def learn(body, cases, rulings, budget, rng, room=8) -> tuple[Skill | None, int]:
    """Study, then hold the word as a table that calls can use."""
    lesson, spent = study(body, cases, rulings, budget, rng, room)
    return (None if lesson is None else lesson.skill()), spent


@dataclass
class Brain:
    body: Body
    words: dict[int, Skill] = field(default_factory=dict)

    def room(self, size: int) -> int:
        return size - sum(skill.size for skill in self.words.values())


class Culture:
    """What a village inherits. This base passes nothing on; arms fill it in."""

    quorum = QUORUM

    def found(self, village: Village) -> None:
        """Called once, while the founders still know everything."""

    def teach(
        self, village: Village, body: Body, word: int, budget: int, room: int
    ) -> tuple[Skill | None, int]:
        return None, 0

    def sleep(self, village: Village, word: int) -> None:
        """Called for every word before each generation's deaths."""

    def overrule(self, village: Village, word: int, deviant: Skill, inputs: np.ndarray) -> bool:
        """Food has judged a deviant right. True if public memory changed."""
        return False

    def upholds(self, word: int, skill: Skill) -> bool:
        """Does this carrier agree with the public memory of the word?"""
        return True


@dataclass(frozen=True)
class LawSettings:
    memory: int = 6  # cases per word
    majority: float = 0.6
    questions: int = 48  # call-site inputs put to the elders per word and generation
    readers: int = 3  # strangers who must agree that a case is redundant
    dreams: int = 1  # misreadings dreamt per word and generation
    amendments: int = 1  # cases that separate new meaning from old after an overruling
    # Knobs of the rivals, so that they are tuned as hard as the mechanism:
    anywhere: bool = False  # take random cases from all states, not from the call site
    agreed: float = 0.0  # an apprentice drops answers fewer carriers than this agree on
    pooled: bool = False  # an apprentice also studies the remembered cases


class CaseLaw(Culture):
    """The full mechanism."""

    chosen = True  # False admits a random case instead of the disputed one
    overrules = True
    closes_at: int | None = None  # generation at which the law stops living

    def __init__(self, settings: LawSettings = LawSettings()) -> None:
        self.settings = settings
        self.dockets: list[Docket] = []
        self.evaluations = 0
        self.changes = 0

    def found(self, village: Village) -> None:
        self.dockets = []
        for word in range(len(village.world.words)):
            cases = village.inputs(word, self.settings.memory, self.settings.anywhere)
            self.dockets.append(Docket(cases, village.ruling(word)[cases]))

    def closed(self, village: Village) -> bool:
        return self.closes_at is not None and village.generation >= self.closes_at

    def teach(self, village, body, word, budget, room):
        docket = self.dockets[word]
        return learn(body, docket.cases, docket.rulings, budget, village.rng, room)

    def upholds(self, word: int, skill: Skill) -> bool:
        docket = self.dockets[word]
        return bool((skill.table[docket.cases] == docket.rulings).all())

    def _read(self, village: Village, docket: Docket) -> Lesson | None:
        """How would a stranger, of a random body, read this law?"""
        lesson, spent = study(
            village.stranger(), docket.cases, docket.rulings, CHILDHOOD, village.rng
        )
        self.evaluations += spent
        return lesson

    def sleep(self, village: Village, word: int) -> None:
        if self.closed(village):
            return
        for _ in range(self.settings.dreams):
            self._dream(village, word)

    def _dream(self, village: Village, word: int) -> None:
        elders = village.carriers(word)
        if len(elders) < 3:
            return
        docket = self.dockets[word]
        misreading = self._read(village, docket)
        if misreading is None:
            return  # nobody could tell which case is redundant
        asked = village.call_site(word, self.settings.questions)
        ruling = village.ruling(word)[asked]
        share = np.mean([skill.table[asked] == ruling for skill in elders], axis=0)
        settled = share >= self.settings.majority
        allowed = np.broadcast_to(self._contested(village, docket, asked, ruling), len(asked))
        settled &= allowed
        disputed = np.flatnonzero((misreading.answers(asked) != ruling) & settled)
        if not len(disputed):
            return
        if not self.chosen:
            disputed = np.flatnonzero(allowed)
        pick = village.rng.choice(disputed.tolist())
        fuller = docket.plus(asked[pick], ruling[pick])
        for index in village.rng.sample(range(len(docket.cases)), min(3, len(docket.cases))):
            if self._implied(village, fuller, index):
                self.dockets[word] = fuller.without(index)
                self.changes += 1
                return

    def _contested(self, village, docket, asked, ruling) -> np.ndarray | bool:
        """Which rulings may be admitted at all. Everything here; the review narrows it."""
        return True

    def _implied(self, village: Village, docket: Docket, index: int) -> bool:
        """Do strangers who never see this case still rule it the same way?"""
        rest = docket.without(index)
        for _ in range(self.settings.readers):
            reading = self._read(village, rest)
            if reading is None or (reading.answers(docket.cases[[index]]) != docket.rulings[index]):
                return False
        return True

    def overrule(self, village, word, deviant, inputs):
        if not self.overrules or self.closed(village):
            return False
        docket = self.dockets[word]
        before, after = village.ruling(word)[inputs], deviant.table[inputs]
        split = inputs[before != after][: self.settings.amendments]
        kept = docket.cases[len(split) :]
        cases = np.append(kept, split)
        self.dockets[word] = Docket(cases, deviant.table[cases])
        return True


class Village:
    """Bodies, brains, calls, childhood, death and food. The same for every arm."""

    def __init__(self, world: World, culture: Culture, seed: int) -> None:
        self.world = world
        self.settings: Settings = world.settings
        self.culture = culture
        self.rng = random.Random(f"case_law village {seed}")
        self.draws = np.random.default_rng([seed, 202])
        self.generation = 0
        self.brains = [Brain(body) for body in world.bodies[-1]]
        self._rulings: dict[int, np.ndarray | None] = {}
        self.adopted = 0
        self._found()

    # -- who knows what -------------------------------------------------------

    def carriers(self, word: int) -> list[Skill]:
        return [brain.words[word] for brain in self.brains if word in brain.words]

    def _changed(self, word: int) -> None:
        self._rulings.pop(word, None)

    def ruling(self, word: int) -> np.ndarray | None:
        """The plurality output of up to a quorum of living carriers, on every state."""
        if word not in self._rulings:
            skills = self.carriers(word)
            if not skills:
                self._rulings[word] = None
            else:
                skills = self.rng.sample(skills, min(self.culture.quorum, len(skills)))
                votes = np.stack([skill.table for skill in skills])
                support = (votes[:, None] == votes[None]).sum(0)
                self._rulings[word] = votes[support.argmax(0), np.arange(STATES)]
        return self._rulings[word]

    def call_site(self, word: int, count: int) -> np.ndarray:
        """Inputs this word really receives, as the village now performs the steps before it."""
        task, position = self.rng.choice(self.world.sites[word])
        states = self.raw(count)
        for earlier in self.world.spellings[task][:position]:
            ruling = self.ruling(earlier)
            if ruling is not None:
                states = ruling[states]
        return states.astype(np.int64)

    def inputs(self, word: int, count: int, anywhere: bool) -> np.ndarray:
        return self.draws.integers(0, STATES, count) if anywhere else self.call_site(word, count)

    def raw(self, count: int) -> np.ndarray:
        """Raw materials as this world hands them out: every state equally often."""
        return self.draws.integers(0, STATES, count)

    def stranger(self) -> Body:
        """A random newborn that might one day have to read the law."""
        share = self.settings.instruction_share
        own = tuple(i for i in range(len(INSTRUCTIONS)) if self.rng.random() < share)
        neural = self.rng.random() < self.settings.neural_share
        return Body("neural" if neural else "symbolic", own or (0,), self.rng.randrange(2**31))

    # -- birth and death ------------------------------------------------------

    def _next_word(self, brain: Brain, tried: set[int]) -> int | None:
        """The word with the fewest carriers for its demand that still fits."""
        room = brain.room(self.settings.brain)
        scarce = []
        for word, program in enumerate(self.world.words):
            size = NEURAL_SIZE if brain.body.kind == "neural" else len(program)
            if size <= room and word not in brain.words and word not in tried:
                need = len(self.carriers(word)) / len(self.world.sites[word])
                scarce.append((need, self.rng.random(), word))
        return min(scarce)[2] if scarce else None

    def _found(self) -> None:
        everything = np.arange(STATES)
        for brain in self.brains:
            while (word := self._next_word(brain, set())) is not None:
                program = self.world.words[word]
                if brain.body.kind == "neural":
                    reading = prior.read(everything, table(program), brain.body.wiring)
                    brain.words[word] = Skill(reading, NEURAL_SIZE, None)
                else:
                    brain.words[word] = Skill(table(program), len(program), program)
        self.culture.found(self)

    def _childhood(self, brain: Brain) -> None:
        budget, tried = CHILDHOOD, set()
        while budget > 0 and (word := self._next_word(brain, tried)) is not None:
            tried.add(word)
            room = brain.room(self.settings.brain)
            skill, spent = self.culture.teach(self, brain.body, word, budget, room)
            budget -= max(spent, 1)
            if skill is not None:
                brain.words[word] = skill
                self._changed(word)

    # -- food judges deviants -------------------------------------------------

    def _run(
        self,
        spelling: Sequence[int],
        states: np.ndarray,
        word: int = -1,
        deviant: Skill | None = None,
    ) -> np.ndarray | None:
        """Perform a pipeline, with one word done the deviant's way if there is one."""
        for step in spelling:
            ruling = deviant.table if step == word else self.ruling(step)
            if ruling is None:
                return None
            states = ruling[states]
        return states

    def _trials(self) -> None:
        """Someone does one word of a failing pipeline differently. Only food judges.

        A deviant must pay over all the pipelines that use the word: judged on one
        pipeline alone, a wrong word that happens to cancel another error would win.
        """
        spellings = self.world.spellings
        materials = self.raw(TASTED)
        food = [goal(self.world, self.generation, t, materials) for t in range(len(spellings))]

        def eaten(task: int, word: int = -1, deviant: Skill | None = None) -> float:
            made = self._run(spellings[task], materials, word, deviant)
            return 0.0 if made is None else float((made == food[task]).mean())

        usual = [eaten(task) for task in range(len(spellings))]
        for _ in range(self.settings.trials):
            task = self.rng.randrange(len(spellings))
            if usual[task] > 0.8:
                continue
            word = self.rng.choice(spellings[task])
            authors = [
                b for b in self.brains if word in b.words and b.words[word].program is not None
            ]
            if not authors:
                continue
            author = self.rng.choice(authors)
            program = edit(author.words[word].program, self.rng)
            size = max(len(program), 1)
            if size - author.words[word].size > author.room(self.settings.brain):
                continue
            deviant = Skill(table(program), size, program)
            if eaten(task, word, deviant) <= usual[task] + FOOD_GAIN:
                continue
            users = {t for t, _ in self.world.sites[word]}
            if sum(eaten(t, word, deviant) - usual[t] for t in users) > FOOD_GAIN:
                self._adopt(author, word, deviant)
                usual = [eaten(t) for t in range(len(spellings))]

    def _adopt(self, author: Brain, word: int, deviant: Skill) -> None:
        self.adopted += 1
        inputs = self.call_site(word, WITNESSED)
        amended = self.culture.overrule(self, word, deviant, inputs)
        author.words[word] = deviant
        for brain in self.rng.sample(self.brains, WITNESSES):
            if brain is author:
                continue
            room = brain.room(self.settings.brain)
            if word in brain.words:
                room += brain.words[word].size
            skill, _ = learn(
                brain.body, inputs, deviant.table[inputs], CHILDHOOD, self.rng, max(room, 0)
            )
            if skill is not None:
                brain.words[word] = skill
        if amended:  # whoever contradicts the new law must learn the word again
            stale = [
                brain
                for brain in self.brains
                if word in brain.words and not self.culture.upholds(word, brain.words[word])
            ]
            for brain in stale:  # they fall silent first, so nobody is taught the old meaning
                del brain.words[word]
            for brain in stale:
                self._changed(word)
                room = brain.room(self.settings.brain)
                skill, _ = self.culture.teach(self, brain.body, word, CHILDHOOD, room)
                if skill is not None:
                    brain.words[word] = skill
        self._changed(word)

    # -- the generations ------------------------------------------------------

    def harvest(self) -> float:
        """Mean share of materials turned into food, times the chance every call is heard."""
        materials = self.world.materials[self.generation]
        total = 0.0
        for task, spelling in enumerate(self.world.spellings):
            made = self._run(spelling, materials)
            if made is not None:
                food = goal(self.world, self.generation, task, materials)
                heard = self.settings.call_success ** len(spelling)
                total += float((made == food).mean()) * heard
        return total / len(self.world.spellings)

    def fidelity(self, kind: str) -> float | None:
        """How often one carrier of this kind is right on what the word really receives."""
        materials, right = self.world.materials[self.generation], []
        truth = self.world.truth[self.generation]
        for spelling in self.world.spellings:
            states = materials
            for word in spelling:
                answer = table(truth[word])[states]
                right += [
                    float((brain.words[word].table[states] == answer).mean())
                    for brain in self.brains
                    if brain.body.kind == kind and word in brain.words
                ]
                states = answer
        return float(np.mean(right)) if right else None

    def misreading_rate(self, word: int, readers: int = 20) -> float:
        """Share of all states a stranger gets wrong after reading this docket."""
        wrong = []
        truth = table(self.world.truth[self.generation][word])
        for _ in range(readers):
            skill, _ = self.culture.teach(self, self.stranger(), word, CHILDHOOD, 8)
            wrong.append(1.0 if skill is None else float((skill.table != truth).mean()))
        return float(np.mean(wrong))

    def live(self) -> list[float]:
        """Every generation: dream, die, be born, try deviants, eat."""
        scores = []
        self.right: dict[str, list[float]] = {"symbolic": [], "neural": []}
        judged_from = self.settings.generations // 2
        for self.generation in range(self.settings.generations):
            self._rulings.clear()  # a new day, a new quorum
            for word in range(len(self.world.words)):
                self.culture.sleep(self, word)
            dead = np.flatnonzero(self.world.deaths[self.generation])
            for i in dead:
                self.brains[i] = Brain(self.world.bodies[self.generation][i])
            self._rulings.clear()
            for i in dead:
                self._childhood(self.brains[i])
            self._trials()
            scores.append(self.harvest())
            if self.generation >= judged_from and self.generation % 5 == 0:
                for kind, seen in self.right.items():
                    if (share := self.fidelity(kind)) is not None:
                        seen.append(share)
        return scores
