"""Case Law: the same world for every arm, a known answer, and ablations that ablate."""

import random
from dataclasses import replace

import numpy as np
import pytest

from kronos_lab.experiments.case_law import mechanism as law
from kronos_lab.experiments.case_law import world as w


def test_instruction_tables_match_the_register_machine():
    state = w.encode(np.array([[1, 5, 2, 4]]))
    add = w.INSTRUCTIONS.index("add")
    sort = w.INSTRUCTIONS.index("sort")
    assert w.decode(w.table((add,))[state]).tolist() == [[0, 5, 2, 4]]
    assert w.decode(w.table((sort,))[state]).tolist() == [[1, 2, 5, 4]]
    assert (w.table((add, sort)) == w.table((sort,))[w.table((add,))]).all()


def test_a_seed_fixes_the_world():
    a, b, other = w.make_world(3), w.make_world(3), w.make_world(4)
    assert w.fingerprint(a) == w.fingerprint(b) != w.fingerprint(other)


def test_words_rebuild_every_pipeline_and_a_season_changes_one_word():
    world = w.make_world(5)
    for task, spelling in zip(world.tasks, world.spellings, strict=True):
        assert (w.table(task) == w.table(sum((world.words[i] for i in spelling), ()))).all()
    before, after = world.truth[0], world.truth[-1]
    assert 1 <= sum(x != y for x, y in zip(before, after, strict=True)) <= len(world.seasons)


def test_the_search_recovers_a_known_program_from_well_chosen_cases():
    target = w.table((w.INSTRUCTIONS.index("add"), w.INSTRUCTIONS.index("rotate")))
    cases = np.random.default_rng(0).integers(0, w.STATES, 12)
    program, spent = law.synthesise(
        cases, target[cases], range(w.BASE), 20_000, random.Random(0)
    )
    assert (w.table(program) == target).all() and 0 < spent < 20_000


def test_the_search_admits_defeat_when_the_cases_are_beyond_the_budget():
    cases = np.arange(20)
    program, spent = law.synthesise(cases, cases[::-1], range(w.BASE), 500, random.Random(0))
    assert program is None and spent == 500


@pytest.mark.parametrize("kind", ["symbolic", "neural"])
def test_both_kinds_of_brain_learn_a_word_from_cases_alone(kind):
    target = w.table((w.INSTRUCTIONS.index("add"),))
    cases = np.random.default_rng(1).integers(0, w.STATES, 24)
    body = w.Body(kind, tuple(range(w.BASE)), 7)
    skill, _ = law.learn(body, cases, target[cases], 6000, random.Random(0))
    assert (skill.table == target).mean() > 0.95


def one_word_village(word, docket, culture=None):
    """A village whose founders all know one word, with a docket chosen by the test."""
    world = replace(
        w.make_world(0),
        tasks=(word,),
        words=(word,),
        spellings=((0,),),
        sites=(((0, 0),),),
        truth=((word,),) * w.Settings().generations,
    )
    village = law.Village(world, culture or law.CaseLaw(), 0)
    village.culture.dockets[0] = docket
    return village


ADD = (w.INSTRUCTIONS.index("add"),)


def blind_docket():
    """'add' shown only on inputs whose second register is zero: it reads as 'do nothing'."""
    cases = w.encode(np.array([[a, 0, b, 3] for a, b in ((1, 2), (4, 0), (5, 5))]))
    return law.Docket(cases, w.table(ADD)[cases])


def test_a_docket_that_hides_a_misreading_gets_the_case_that_exposes_it():
    village = one_word_village(ADD, blind_docket())
    before = village.misreading_rate(0)
    for _ in range(12):
        village.culture.sleep(village, 0)
    docket = village.culture.dockets[0]
    assert len(docket.cases) == 3, "the case memory has a hard cap"
    assert (w.table(ADD)[docket.cases] == docket.rulings).all()
    assert before > 0.75 and village.misreading_rate(0) < before - 0.4
