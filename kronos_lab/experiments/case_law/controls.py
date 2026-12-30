"""Ablations of case law, and the rivals it has to beat with equal information."""

from __future__ import annotations

import numpy as np

from .mechanism import (
    GOOD_ENOUGH,
    NEURAL_SIZE,
    CaseLaw,
    Culture,
    Docket,
    LawSettings,
    Skill,
    learn,
)
from .world import STATES, table

# ---- ablations: one load-bearing part removed each time ----------------------


class RandomCase(CaseLaw):
    """Same trigger, questions and dream compute, but the admitted case is random."""

    chosen = False


class Frozen(CaseLaw):
    """The law stops living at generation 10: no more dreams, no more overruling."""

    closes_at = 10


class NoOverruling(CaseLaw):
    """Dreams go on, but food never amends a docket."""

    overrules = False


class OneVoice(CaseLaw):
    """No quorum: a single carrier answers each word."""

    quorum = 1


# ---- rivals -------------------------------------------------------------------


class Fossil(CaseLaw):
    """Random founding cases kept for ever. Food may still amend them."""

    def sleep(self, village, word):
        return


class Apprentice(Culture):
    """No chosen cases. Each newborn puts as many questions to the living carriers as
    case law puts per word and generation; the last few answers outlive the carriers."""

    def __init__(self, settings: LawSettings = LawSettings()) -> None:
        self.settings = settings
        self.dockets: list[Docket] = []

    def _ask(self, village, word: int) -> Docket | None:
        ruling = village.ruling(word)
        if ruling is None:
            return None
        cases = village.inputs(word, self.settings.questions, self.settings.anywhere)
        if self.settings.agreed:
            votes = [skill.table[cases] == ruling[cases] for skill in village.carriers(word)]
            sure = np.mean(votes, axis=0) >= self.settings.agreed
            cases = cases[sure] if sure.any() else cases
        return Docket(cases, ruling[cases])

    def _remember(self, word: int, docket: Docket) -> None:
        memory = self.settings.memory
        while len(docket.cases) < memory:  # few answers were agreed on: say them twice
            docket = docket.plus(docket.cases, docket.rulings)
        self.dockets[word] = Docket(docket.cases[-memory:], docket.rulings[-memory:])

    def found(self, village):
        answers = [self._ask(village, word) for word in range(len(village.world.words))]
        self.dockets = list(answers)
        for word, docket in enumerate(answers):
            self._remember(word, docket)

    def teach(self, village, body, word, budget, room):
        docket, old = self._ask(village, word), self.dockets[word]
        if docket is None:
            docket = old
        else:
            self._remember(word, docket)
            if self.settings.pooled:
                docket = docket.plus(old.cases, old.rulings)
        return learn(body, docket.cases, docket.rulings, budget, village.rng, room)

    def overrule(self, village, word, deviant, inputs):
        self._remember(word, Docket(inputs, deviant.table[inputs]))
        return True

    def upholds(self, word, skill):
        docket = self.dockets[word]
        return bool((skill.table[docket.cases] == docket.rulings).all())


class Archive(Culture):
    """Written code plus the best translator.

    The program of every word is on file. A body that has its instructions copies it.
    Any other body, symbolic or neural, is taught by the filed program itself, which
    answers as many questions as the learner can use.
    """

    def __init__(self, questions: int = 64, close_enough: float = GOOD_ENOUGH) -> None:
        self.questions = questions  # for a symbolic body; a neural one sees every state
        self.close_enough = close_enough  # below this a carrier must learn the word again
        self.programs: list = []

    def found(self, village):
        self.programs = list(village.world.words)

    def teach(self, village, body, word, budget, room):
        program = self.programs[word]
        if body.kind == "symbolic" and set(program) <= set(body.instructions):
            size = max(len(program), 1)
            return (Skill(table(program), size, program), 1) if size <= room else (None, 1)
        return self._translate(village, body, table(program), budget, room)

    def _translate(self, village, body, filed: np.ndarray, budget, room):
        if body.kind == "neural":
            cases = np.arange(STATES)
        else:
            cases = village.draws.choice(STATES, self.questions, replace=False)
        return learn(body, cases, filed[cases], budget, village.rng, room)

    def overrule(self, village, word, deviant, inputs):
        self.programs[word] = deviant.program
        return True

    def upholds(self, word, skill):
        return bool((skill.table == table(self.programs[word])).mean() >= self.close_enough)


class Oracle(Culture):
    """Upper bound: every carrier always holds today's right behaviour. Only capacity,
    death and unheard calls are left."""

    def teach(self, village, body, word, budget, room):
        program = village.world.truth[village.generation][word]
        size = NEURAL_SIZE if body.kind == "neural" else len(village.world.words[word])
        return (Skill(table(program), size, None) if size <= room else None), 1

    def sleep(self, village, word):
        today = table(village.world.truth[village.generation][word])
        for brain in village.brains:
            if word in brain.words:
                brain.words[word] = Skill(today, brain.words[word].size, None)
