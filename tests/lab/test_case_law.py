"""Case Law: the same world for every arm, a known answer, and ablations that ablate."""

import random
from dataclasses import replace

import numpy as np
import pytest

from kronos_lab.experiments.case_law import arms, prior, review
from kronos_lab.experiments.case_law import controls as c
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
    program, spent = law.synthesise(cases, target[cases], range(w.BASE), 20_000, random.Random(0))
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


TINY = w.Settings(tasks=3, villagers=8, generations=4, seasons=(2,), trials=10)
ADD = (w.INSTRUCTIONS.index("add"),)


def blind_docket():
    """'add' shown only on inputs whose second register is zero: it reads as 'do nothing'."""
    cases = w.encode(np.array([[a, 0, b, 3] for a, b in ((1, 2), (4, 0), (5, 5))]))
    return law.Docket(cases, w.table(ADD)[cases])


def test_a_docket_that_hides_a_misreading_gets_the_case_that_exposes_it():
    village = one_word_village(ADD, blind_docket())
    before = village.misreading_rate(0, 10)
    for _ in range(8):
        village.culture.sleep(village, 0)
    docket = village.culture.dockets[0]
    assert len(docket.cases) == 3, "the case memory has a hard cap"
    assert (w.table(ADD)[docket.cases] == docket.rulings).all()
    assert before > 0.75 and village.misreading_rate(0, 10) < before - 0.4


# ---- each ablation removes its part, and only that ---------------------------


def held(village):
    return [d.cases.tolist() + d.rulings.tolist() for d in village.culture.dockets]


def test_the_random_case_arm_admits_cases_nobody_disputed():
    def admitted(culture):
        found = []
        village = one_word_village(ADD, blind_docket(), culture)
        for _ in range(40):
            village.culture.dockets[0] = blind_docket()
            start = set(blind_docket().cases.tolist())
            village.culture.sleep(village, 0)
            found += set(village.culture.dockets[0].cases.tolist()) - start
        return w.decode(np.array(found))[:, 1]

    assert (admitted(law.CaseLaw()) != 0).all()  # adding zero is never in dispute
    assert (admitted(c.RandomCase()) == 0).any()


def test_a_fossil_never_dreams_and_a_frozen_law_stops():
    fossil = one_word_village(ADD, blind_docket(), c.Fossil())
    frozen = one_word_village(ADD, blind_docket(), c.Frozen())
    for village, generation in ((fossil, 0), (frozen, 10)):
        village.generation = generation
        start = held(village)
        for _ in range(10):
            village.culture.sleep(village, 0)
        assert held(village) == start
    frozen.generation = 9
    for _ in range(10):
        frozen.culture.sleep(frozen, 0)
    assert held(frozen) != start


def test_only_a_law_that_can_be_overruled_takes_on_a_new_meaning():
    subtract = (w.INSTRUCTIONS.index("subtract"),)
    deviant = law.Skill(w.table(subtract), 1, subtract)
    asked = np.arange(0, w.STATES, 27)
    for culture, moved in ((law.CaseLaw(), True), (c.Fossil(), True), (c.NoOverruling(), False)):
        village = one_word_village(ADD, blind_docket(), culture)
        assert culture.overrule(village, 0, deviant, asked) is moved
        docket = culture.dockets[0]
        meaning = subtract if moved else ADD
        assert (w.table(meaning)[docket.cases] == docket.rulings).all()
        assert culture.upholds(0, deviant) is moved


def test_a_quorum_outvotes_a_carrier_who_is_wrong_and_one_voice_does_not():
    def wrong_days(culture):
        village = one_word_village(ADD, blind_docket(), culture)
        village.brains = village.brains[:5]
        village.brains[0].words[0] = law.Skill(w.IDENTITY, 1, ())
        wrong = 0
        for _ in range(60):
            village._rulings.clear()
            wrong += bool((village.ruling(0) != w.table(ADD)).mean() > 0.05)
        return wrong

    assert wrong_days(law.CaseLaw()) == 0 < wrong_days(c.OneVoice())


# ---- the rivals are as strong as they claim ----------------------------------


def test_the_archive_is_copied_by_bodies_that_can_run_it_and_translated_for_the_rest():
    village = one_word_village(ADD, blind_docket())
    archive = c.Archive()
    archive.found(village)
    able = w.Body("symbolic", tuple(range(w.BASE)), 0)
    unable = w.Body("symbolic", tuple(i for i in range(20) if i != ADD[0]), 0)
    network = w.Body("neural", (0,), 1)
    skill, spent = archive.teach(village, able, 0, 6000, 8)
    assert skill.program == ADD and spent == 1
    skill, spent = archive.teach(village, unable, 0, 6000, 8)
    assert ADD[0] not in skill.program and (skill.table == w.table(ADD)).all() and spent > 1
    skill, _ = archive.teach(village, network, 0, 6000, 8)
    assert skill.program is None and (skill.table == w.table(ADD)).mean() > 0.95


def test_a_neural_readout_means_nothing_in_another_brain():
    cases = np.arange(w.STATES)
    taught = w.table(ADD)
    readout = prior.study(cases, taught, 0)
    assert (prior.act(readout, 0, slice(None)) == taught).mean() > 0.95
    assert (prior.act(readout, 1, slice(None)) == taught).mean() < 0.1


def test_every_arm_gets_the_same_world_and_leaves_it_as_it_was(monkeypatch):
    seen = {}

    def spy(culture, world, seed):
        village = law.Village(world, culture, seed)
        before = w.fingerprint(world)
        village.live()
        assert w.fingerprint(world) == before
        seen.setdefault(world.seasons, set()).add(before)
        return {"harvest": 0.0, "neural_fidelity": 0.0}

    monkeypatch.setattr(arms, "live", spy)
    monkeypatch.setattr(arms, "SMOKE", TINY)
    for arm in arms.ARMS:
        arms.run(arm, 2, "smoke")
    assert all(len(prints) == 1 for prints in seen.values())


def test_equal_memory_and_equal_questions():
    sizes = {}
    for name in ("case_law", "random_case", "fossil", "fossil_x1.5", "apprentice"):
        village = law.Village(w.make_world(1, TINY), arms.ARMS[name](), 1)
        village.live()
        sizes[name] = {len(d.cases) for d in village.culture.dockets}
    memory = arms.LAW.memory
    assert sizes.pop("fossil_x1.5") == {memory * 3 // 2}
    assert all(size == {memory} for size in sizes.values())
    assert c.Apprentice(arms.LAW).settings.questions == arms.LAW.questions


def test_a_run_is_a_pure_function_of_its_arguments(monkeypatch):
    monkeypatch.setattr(arms, "SMOKE", TINY)
    assert arms.run("case_law", 0, "smoke") == arms.run("case_law", 0, "smoke")


def test_the_world_defeats_an_agent_that_only_eats_and_feeds_a_perfect_culture():
    assert arms.run("reactive", 0, "smoke")["harvest"] < 0.1
    assert arms.run("oracle", 0, "smoke")["harvest"] > 0.75


def test_an_apprentice_relearns_an_overruled_word_from_those_who_changed():
    """The rival must not be taught the old meaning by a ruling cached before the change."""
    subtract = (w.INSTRUCTIONS.index("subtract"),)
    deviant = law.Skill(w.table(subtract), 1, subtract)
    village = one_word_village(ADD, blind_docket(), c.Apprentice(arms.ASKING))
    author = next(b for b in village.brains if b.body.kind == "symbolic" and 0 in b.words)
    village.ruling(0)  # the village has performed the word its old way today
    village._adopt(author, 0, deviant)
    docket = village.culture.dockets[0]
    assert (w.table(subtract)[docket.cases] == docket.rulings).mean() > 0.9


# ---- the independent review's arms -------------------------------------------


def test_a_canon_dreams_on_the_first_night_only():
    village = one_word_village(ADD, blind_docket(), review.Canon())
    village.culture.sleep(village, 0)
    known = held(village)
    assert (w.decode(village.culture.dockets[0].cases)[:, 1] != 0).any()
    village.generation = 1
    village.culture.sleep(village, 0)
    assert held(village) == known


def test_a_truthful_dream_never_admits_a_wrong_ruling():
    for base in (law.CaseLaw, c.RandomCase):
        wrong = {}
        for culture in (base(), review.truthful(base)()):
            village = one_word_village(ADD, blind_docket(), culture)
            subtract = w.table((w.INSTRUCTIONS.index("subtract"),))
            for brain in village.brains:  # everybody errs on half of the states
                mixed = np.where(np.arange(w.STATES) % 2, w.table(ADD), subtract)
                brain.words[0] = law.Skill(mixed, 1, None)
            village._rulings.clear()
            found = 0
            for _ in range(40):
                culture.dockets[0] = blind_docket()
                culture.sleep(village, 0)
                docket = culture.dockets[0]
                found += int((w.table(ADD)[docket.cases] != docket.rulings).sum())
            wrong[type(culture).__name__] = found
        assert wrong.pop("Truthful") == 0 < min(wrong.values())


def test_wanderers_see_only_the_materials_of_the_land_they_live_in():
    world = w.make_world(1, w.Settings())
    village = review.Wanderers(world, c.Fossil(), 1)
    seen = [set(village.land(g).tolist()) for g in (0, 11, 12, 79)]
    assert seen[0] == seen[1] != seen[2] and all(len(s) == 81 for s in seen)
    village.generation = 30
    assert set(village.raw(500).tolist()) <= set(village.land(30).tolist())
    assert set(village.world.materials[30].tolist()) <= set(village.land(30).tolist())
