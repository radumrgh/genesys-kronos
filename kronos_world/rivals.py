"""The simple rivals every new mind must beat (section 9 of the design).

Ported from the frozen prototype with every random draw in its old place: a full run
gives the recorded food to the last digit. Do not reorder draws here.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from kronos_world.minds import Arm, Mind, Plan, by_name, cook, read, watch, write
from kronos_world.physics import CODES, DOSES, MAX_STEPS, STRENGTHS, TREATMENTS
from kronos_world.recipes import count_steps, instinct, recipe_number, tidy, vary
from kronos_world.valley import ATE, HAS_READ, WORN, Inscription, News

FREE_MEMORY = "one free, perfect memory for the whole village"


def place_by_instinct(mind: Mind, person: int) -> tuple[int, np.ndarray]:
    """The open pit that promises most food per tick to somebody who only has instinct."""
    eyes = mind.eyes[person]
    known = [instinct(look) for look in eyes.pit_look]
    ticks = eyes.gather_ticks + 1
    best = int(np.argmax([born_with.food / (ticks + born_with.steps) for born_with in known]))
    return best, known[best].recipe


class FixedRule(Mind):
    """Look of the pit -> recipe. No memory, no learning."""

    def decide(self, person: int) -> Plan:
        return cook(*place_by_instinct(self, person))


class Memory:
    """What somebody knows: per pit and recipe, how much was seen and what it gave."""

    def __init__(self) -> None:
        self.row_of: dict[tuple[int, int], int] = {}
        self.recipe_of: dict[int, int] = {}  # recipe number -> place in ``recipes``
        self.recipes: list[np.ndarray] = []
        self.rows = 0
        size = 64
        self.pit = np.zeros(size, int)
        self.look = np.zeros((size, 2))
        self.recipe = np.zeros(size, int)
        self.weight = np.zeros(size)
        self.food = np.zeros(size)  # sum of weight * food
        self.steps = np.zeros(size)  # per recipe, not per row

    def add(self, look, pit: int, recipe, food: float, weight: float) -> None:
        number = recipe_number(recipe)
        key = (pit, number)
        if key not in self.row_of:
            self._new_row(key, look, recipe)
        row = self.row_of[key]
        self.weight[row] += weight
        self.food[row] += weight * food

    def _new_row(self, key: tuple[int, int], look, recipe) -> None:
        if self.rows == len(self.pit):
            for name in ("pit", "look", "recipe", "weight", "food", "steps"):
                old = getattr(self, name)
                setattr(self, name, np.concatenate([old, np.zeros_like(old)]))
        pit, number = key
        if number not in self.recipe_of:
            self.recipe_of[number] = len(self.recipes)
            self.recipes.append(np.array(recipe))
            self.steps[len(self.recipes) - 1] = count_steps(recipe)
        row = self.row_of[key] = self.rows
        self.pit[row] = pit
        self.look[row] = look
        self.recipe[row] = self.recipe_of[number]
        self.rows += 1


class Option:
    """The best known recipe at one open pit. ``rate`` is food per tick."""

    __slots__ = ("rate", "place", "recipe")

    def __init__(self, rate: float, place: int, recipe: np.ndarray) -> None:
        self.rate = rate
        self.place = place
        self.recipe = recipe


class Learner(Mind):
    """Remembers what each recipe gave at each pit, repeats the best, varies it a little.

    Pots from pits that look alike count too, but less. With the watching and tablet
    settings at 0 this is the person who learns alone.
    """

    explore = 0.12  # chance to try something new, once grown up
    explore_young = 0.5  # added to it at birth, halving every 180 ticks
    explore_new_pit: float | None = None  # instead: added at a pit nobody knows yet
    other_pit = 0.35  # the most a pot from another pit counts
    look_width = 0.5  # how alike two pits must look for that
    doubt = 0.2  # pots' worth of belief that a recipe gives almost nothing
    trust_instinct = 1.0  # pots' worth of belief in instinct
    trust_others = 0.6  # what somebody else's pot counts, next to an own one
    second_best_pit = 0.1  # mean rank of the pit that is explored

    watch_chance = 0.0
    watch_young = 0.0  # instead of it for the young; 0 = no difference
    read_chance = 0.0
    read_young = 0.0
    write_chance = 0.0
    young = 150  # ticks
    hermit_every = 0  # every n-th person never watches; 0 = none

    def setup(self) -> None:
        self.memories = [Memory() for _ in range(self.people)]
        self.hermits = np.zeros(self.people, bool)
        if self.hermit_every:
            self.hermits[:: self.hermit_every] = True

    def memory_of(self, person: int) -> Memory:
        return self.memories[person]

    def newcomer(self, person: int, parent: int) -> None:
        self.memories[person] = Memory()

    def learn(self, news: News) -> None:
        recipe = news.recipe
        if news.how == HAS_READ and (recipe == WORN).any():  # a worn mark must be guessed
            recipe = [self.random.integers(CODES) if c == WORN else c for c in recipe]
        weight = 1.0 if news.how == ATE else self.trust_others
        self.memory_of(news.person).add(news.look, news.pit, tidy(recipe), news.food, weight)

    def options(self, person: int) -> list[Option]:
        """The best recipe at every open pit, best pit first."""
        eyes, memory = self.eyes[person], self.memory_of(person)
        ticks = float(eyes.gather_ticks + 1)
        rows, recipes = memory.rows, len(memory.recipes)
        if rows:
            weight, food = self._evidence(eyes, memory, rows, recipes)
            expected = (food + self.doubt * 0.06) / (weight + self.doubt)
            rate = expected / (ticks + memory.steps[:recipes])
            top = rate.argmax(1)
        best = []
        for place in range(eyes.open_pits):
            born_with = instinct(eyes.pit_look[place])
            promise = born_with.food
            known = memory.recipe_of.get(born_with.number)
            if known is not None:  # the promise gives way to what was tasted
                promise = (food[place, known] + self.trust_instinct * promise) / (
                    weight[place, known] + self.trust_instinct
                )
            option = Option(promise / (ticks + born_with.steps), place, born_with.recipe)
            if rows and rate[place, top[place]] > option.rate:
                option = Option(rate[place, top[place]], place, memory.recipes[top[place]])
            best.append(option)
        best.sort(key=lambda option: -option.rate)
        return best

    def _evidence(self, eyes, memory: Memory, rows: int, recipes: int):
        """Weight and weighted food per open pit and recipe."""
        distance = ((eyes.pit_look[:, None] - memory.look[None, :rows]) ** 2).sum(-1)
        counts = np.where(
            eyes.pit_number[:, None] == memory.pit[None, :rows],
            1.0,
            self.other_pit * np.exp(-distance / (2 * self.look_width**2)),
        )
        pits = eyes.open_pits
        cell = (memory.recipe[:rows] + recipes * np.arange(pits)[:, None]).ravel()
        return tuple(
            np.bincount(cell, (counts * known[:rows]).ravel(), recipes * pits).reshape(pits, -1)
            for known in (memory.weight, memory.food)
        )

    def try_something(self, person: int, options: list[Option]) -> Plan:
        rank = int(self.random.exponential(self.second_best_pit))
        option = options[min(rank, len(options) - 1)]
        return cook(option.place, self.new_recipe(person, option))

    def new_recipe(self, person: int, option: Option) -> np.ndarray:
        """A variation not yet tried here; a bigger step when all near ones were."""
        tried = self.memory_of(person).row_of
        pit = int(self.eyes[person].pit_number[option.place])
        recipe = vary(option.recipe, self.random)
        for attempt in range(12):
            if (pit, recipe_number(recipe)) not in tried:
                break
            recipe = vary(option.recipe, self.random)
            if attempt >= 6:
                recipe = vary(recipe, self.random)
        return recipe

    def decide(self, person: int) -> Plan:
        return self.ask_others(person) or self.use_memory(person)

    def ask_others(self, person: int) -> Plan | None:
        """Sometimes watch, read or write instead of cooking."""
        eyes, random = self.eyes[person], self.random
        age = eyes.age[person]
        chance = random.random()
        if self.hermits[person]:
            chance = 1.0
        if chance < self._chance(self.watch_chance, self.watch_young, age):
            cooks = eyes.neighbours_with_a_pot()
            if len(cooks):  # the best fed of a few neighbours
                few = random.choice(cooks, min(6, len(cooks)), replace=False)
                return watch(few[eyes.energy[few].argmax()])
        elif self.read_chance and random.random() < self._chance(
            self.read_chance, self.read_young, age
        ):
            if eyes.tablet_stands.any():
                return read(random.choice(np.flatnonzero(eyes.tablet_stands)))
        memory = self.memory_of(person)
        if self.write_chance and random.random() < self.write_chance and memory.rows:
            return self._best_known(eyes, memory)
        return None

    def _chance(self, usual: float, young: float, age: int) -> float:
        if young and age < self.young:
            return young
        return usual * (2 if age < 40 else 1)

    def _best_known(self, eyes, memory: Memory) -> Plan | None:
        rows = memory.rows
        weight, food = memory.weight[:rows], memory.food[:rows]
        expected = (food + 0.06 * self.doubt) / (weight + self.doubt)
        row = int(np.argmax(np.where(np.isin(memory.pit[:rows], eyes.pit_number), expected, 0)))
        if weight[row] < 2:
            return None
        recipe = memory.recipes[memory.recipe[row]]
        mean = food[row] / weight[row]
        return write(Inscription(memory.look[row], memory.pit[row], recipe, mean))

    def use_memory(self, person: int) -> Plan:
        options = self.options(person)
        if self.random.random() < self._explore_chance(person, options[0]):
            return self.try_something(person, options)
        return cook(options[0].place, options[0].recipe)

    def _explore_chance(self, person: int, best: Option) -> float:
        eyes = self.eyes[person]
        if self.explore_new_pit is None:
            return self.explore + self.explore_young * 0.5 ** (eyes.age[person] / 180.0)
        memory = self.memory_of(person)
        here = memory.pit[: memory.rows] == eyes.pit_number[best.place]
        known = (memory.weight[: memory.rows] * here).sum()
        return self.explore + self.explore_new_pit * np.exp(-known / 400)


class Habit(NamedTuple):
    pit: int
    recipe: np.ndarray
    food: float
    look: np.ndarray
    place: int | None = None  # set after a move: then the look is that of this place, always


class Imitator(Mind):
    """One recipe and one number in the head: watch now and then, adopt what looked better."""

    watch_chance = 0.15
    explore = 0.2
    learning_rate = 0.3  # how fast the number follows new pots of the same recipe
    believe = 0.8  # how much of a new recipe's food is believed at once
    neighbours = 3
    double_step = 0.0  # chance that a variation is two steps away

    def setup(self) -> None:
        self.habits: list[Habit | None] = [None] * self.people

    def newcomer(self, person: int, parent: int) -> None:
        self.habits[person] = None

    def _rate(self, food: float, recipe) -> float:
        return food / (self.seen.gather_ticks + 1 + count_steps(recipe))

    def learn(self, news: News) -> None:
        recipe, food = tidy(news.recipe), news.food
        habit = self.habits[news.person]
        if habit is None:
            self.habits[news.person] = Habit(news.pit, recipe, food, news.look)
            return
        same_pit = news.pit == habit.pit
        if same_pit and recipe_number(recipe) == recipe_number(habit.recipe):
            food = habit.food + self.learning_rate * (food - habit.food)
            self.habits[news.person] = habit._replace(food=food)
            return
        open_pit = same_pit or news.pit in self.seen.pit_number
        needed = self._rate(habit.food, habit.recipe) * (1.0 if open_pit else 9)
        if self._rate(food, recipe) > needed:
            food = self.believe * food + (1 - self.believe) * habit.food
            self.habits[news.person] = Habit(news.pit, recipe, food, news.look)

    def _move(self, eyes, habit: Habit) -> Habit:
        """To the pit that looks most like the closed one.

        In the prototype somebody who has moved once remembers the look of the place, not
        of the pit, and so stays there when that pit is replaced. Kept for its numbers.
        """
        look = habit.look if habit.place is None else eyes.pit_look[habit.place]
        place = int(((eyes.pit_look - look) ** 2).sum(1).argmin())
        pit = eyes.pit_number[place]
        return Habit(pit, habit.recipe, habit.food * 0.5, look, place)

    def decide(self, person: int) -> Plan:
        eyes, random = self.eyes[person], self.random
        habit = self.habits[person]
        if random.random() < self.watch_chance or habit is None:
            cooks = eyes.neighbours_with_a_pot()
            cooks = cooks[np.isin(eyes.last_pit[cooks], eyes.pit_number)]
            if len(cooks) and (habit is not None or random.random() < 0.9):
                few = random.choice(cooks, min(self.neighbours, len(cooks)), replace=False)
                return watch(few[eyes.energy[few].argmax()])
        if habit is None:
            return cook(*place_by_instinct(self, person))
        if eyes.open_place(habit.pit) is None:
            habit = self.habits[person] = self._move(eyes, habit)
        recipe = habit.recipe
        if random.random() < self.explore:
            twice = random.random() < self.double_step
            recipe = vary(recipe, random)
            if twice:
                recipe = vary(recipe, random)
        return cook(eyes.open_place(habit.pit), recipe)


class CopyTheRichest(Learner):
    """Repeats what the richest living person cooked last, varying it now and then."""

    breaks_physics = "sees the richest person's pot exactly and at no cost"
    needs_valley = True
    explore = 0.1

    def decide(self, person: int) -> Plan:
        valley = self.valley
        there = np.isin(valley.last_pit, valley.pit_number) & valley.alive
        if not there.any():
            option = self.options(person)[0]
            return cook(option.place, option.recipe)
        richest = np.where(there, valley.energy + 1e-6 * valley.last_food, -1).argmax()
        place = np.flatnonzero(valley.pit_number == valley.last_pit[richest])[0]
        recipe = tidy(valley.last_recipe[richest])
        if self.random.random() < self.explore:
            recipe = vary(recipe, self.random)
        return cook(place, recipe)


class SharedTable(Learner):
    """The learner, but all people write into and read from one memory."""

    breaks_physics = FREE_MEMORY
    explore = 0.08
    explore_young = 0.0
    explore_new_pit = 0.4

    def setup(self) -> None:
        super().setup()
        self.memory = Memory()

    def memory_of(self, person: int) -> Memory:
        return self.memory

    def newcomer(self, person: int, parent: int) -> None: ...


RECIPE_FEATURES = MAX_STEPS * CODES + TREATMENTS * TREATMENTS
FEATURES = RECIPE_FEATURES + TREATMENTS * 5 + 3


def features(recipes, look) -> np.ndarray:
    """What a careful table keeper would tabulate: place, neighbours, amounts, look."""
    recipes = np.atleast_2d(recipes)
    count = len(recipes)
    rows = np.arange(count)
    table = np.zeros((count, FEATURES))
    treatment = recipes // STRENGTHS
    amount = np.zeros((count, TREATMENTS))
    for step in range(MAX_STEPS):
        used = recipes[:, step] >= 0
        code = recipes[used, step]
        table[rows[used], step * CODES + code] = 1
        amount[rows[used], treatment[used, step]] += DOSES[code % STRENGTHS]
        if step:
            used = used & (recipes[:, step - 1] >= 0)
            pair = treatment[used, step - 1] * TREATMENTS + treatment[used, step]
            table[rows[used], MAX_STEPS * CODES + pair] += 1
    first, second = np.asarray(look) * 0.5
    blocks = (
        amount * 0.5,
        amount**2 * 0.2,
        amount * first,
        amount * second,
        amount * amount.sum(1, keepdims=True) * 0.1,
    )
    for block, values in enumerate(blocks):
        start = RECIPE_FEATURES + block * TREATMENTS
        table[:, start : start + TREATMENTS] = values
    table[:, -3] = 1
    table[:, -2] = first
    table[:, -1] = second
    return table


class _TorchStream:
    """A random stream of its own for torch, so that nothing else in the process matters."""

    def __init__(self, seed: int) -> None:
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.state = torch.random.get_rng_state()

    def __enter__(self) -> None:
        import torch

        self._outer = torch.random.get_rng_state(), torch.get_num_threads()
        torch.random.set_rng_state(self.state)
        torch.set_num_threads(1)  # the sum of many threads is not reproducible

    def __exit__(self, *error: object) -> None:
        import torch

        self.state = torch.random.get_rng_state()
        state, threads = self._outer
        del self._outer
        torch.random.set_rng_state(state)
        torch.set_num_threads(threads)


class SharedNet(SharedTable):
    """The shared table with small nets on top, which propose what to try next.

    The nets learn the root of the food from features of recipe and look.
    """

    explore = 0.04
    explore_new_pit = 0.3
    nets = 2
    width = 96
    learning_rate = 3e-3
    train_every = 400  # ticks
    batches = 300
    window = 6000  # the last pots that are learned from
    without_net = 0.3  # chance to try a plain variation instead
    optimism = 0.5  # how much disagreement between the nets counts in favour
    queue = 12  # proposals made at once for a pit

    def setup(self) -> None:
        super().setup()
        self.pots: list[np.ndarray] = []
        self.root_food: list[float] = []
        self.models: list | None = None
        self.optimisers: list = []
        self.stream: _TorchStream | None = None
        self.proposals: dict[int, list[np.ndarray]] = {}
        self.last_options: list[Option] = []

    def learn(self, news: News) -> None:
        super().learn(news)
        self.pots.append(features(news.recipe, news.look)[0])
        self.root_food.append(np.sqrt(news.food))

    def after(self, news, born, died) -> None:
        super().after(news, born, died)
        if self.seen.tick % self.train_every == 0 and len(self.pots) > 200:
            self._train()

    def _make_models(self) -> None:
        import torch
        from torch import nn

        self.models = [
            nn.Sequential(
                nn.Linear(FEATURES, self.width),
                nn.SiLU(),
                nn.Linear(self.width, self.width),
                nn.SiLU(),
                nn.Linear(self.width, 1),
            )
            for _ in range(self.nets)
        ]
        self.optimisers = [
            torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=1e-2)
            for model in self.models
        ]

    def _train(self) -> None:
        import torch

        del self.pots[: -self.window], self.root_food[: -self.window]
        inputs = torch.tensor(np.array(self.pots), dtype=torch.float32)
        targets = torch.tensor(np.array(self.root_food), dtype=torch.float32)
        self.proposals = {}
        if self.stream is None:
            self.stream = _TorchStream(self.seed)
        with self.stream:
            if self.models is None:
                self._make_models()
            draw = self._sampler(len(targets))
            for model, optimiser in zip(self.models, self.optimisers):
                for _ in range(self.batches):
                    rows = draw()
                    loss = ((model(inputs[rows])[:, 0] - targets[rows]) ** 2).mean()
                    optimiser.zero_grad()
                    loss.backward()
                    optimiser.step()

    def _sampler(self, count: int):
        import torch

        return lambda: torch.randint(count, (256,))

    def _worth(self, recipes: list[np.ndarray], look) -> np.ndarray:
        """Hoped-for food per tick, up to a constant."""
        import torch

        inputs = torch.tensor(features(np.array(recipes), look), dtype=torch.float32)
        with torch.no_grad():
            guess = torch.stack([model(inputs)[:, 0] for model in self.models]).numpy()
        steps = np.array([count_steps(recipe) for recipe in recipes])
        hope = np.maximum(guess.mean(0) + guess.std(0) * self.optimism, 0) ** 2
        return hope / (self.seen.gather_ticks + 1 + steps)

    def try_something(self, person: int, options: list[Option]) -> Plan:
        self.last_options = options
        return super().try_something(person, options)

    def new_recipe(self, person: int, option: Option) -> np.ndarray:
        if self.models is None or self.random.random() < self.without_net:
            return super().new_recipe(person, option)
        pit = int(self.seen.pit_number[option.place])
        if not self.proposals.get(pit):
            self.proposals[pit] = self._propose(pit, option)
        return self.proposals[pit].pop(0)

    def _starts(self, option: Option) -> list[np.ndarray]:
        here = [other.recipe for other in self.last_options if other.place == option.place]
        return [*here, option.recipe]

    def _collect(self, found: dict, pit: int, start: np.ndarray, most: int) -> None:
        recipe = start
        for _ in range(1 + int(self.random.integers(most))):
            recipe = vary(recipe, self.random)
        number = recipe_number(recipe)
        if (pit, number) not in self.memory.row_of:
            found[number] = recipe

    def _propose(self, pit: int, option: Option) -> list[np.ndarray]:
        found: dict[int, np.ndarray] = {}
        start = self._starts(option)[0]
        for _ in range(300):
            self._collect(found, pit, start, 4)
        recipes = list(found.values())
        order = np.argsort(-self._worth(recipes, self.seen.pit_look[option.place]))
        return [recipes[j] for j in order[: self.queue]]


class NetEnsemble(SharedNet):
    """Three larger nets, trained longer, that search further. The strongest rival."""

    nets = 3
    width = 128
    learning_rate = 2e-3
    train_every = 200
    batches = 250
    window = 8000
    without_net = 0.15
    optimism = 1.0
    queue = 10

    def _sampler(self, count: int):
        import torch

        recent = min(count, 1500)  # recent pits count more
        chance = torch.tensor(np.r_[np.ones(count - recent), np.full(recent, 4.0)])
        return lambda: torch.multinomial(chance, 256, True)

    def _propose(self, pit: int, option: Option) -> list[np.ndarray]:
        """Three rounds of variation, each starting from the best of the one before."""
        memory = self.memory
        pool = self._starts(option)
        rows = np.flatnonzero(memory.pit[: memory.rows] == pit)
        if len(rows):
            ticks = self.seen.gather_ticks + 1 + memory.steps[memory.recipe[rows]]
            rate = memory.food[rows] / (memory.weight[rows] + 0.3) / ticks
            pool += [memory.recipes[memory.recipe[row]] for row in rows[np.argsort(-rate)[:8]]]
        found: dict[int, np.ndarray] = {}
        for _ in range(3):
            for _ in range(250):
                self._collect(found, pit, pool[int(self.random.integers(len(pool)))], 3)
            recipes = list(found.values())
            order = np.argsort(-self._worth(recipes, self.seen.pit_look[option.place]))
            pool = [recipes[j] for j in order[:25]]
        return [recipes[j] for j in order[: self.queue]]


WATCHING = {"watch_chance": 0.1, "watch_young": 0.5}
# A third of the trials, set on valleys 100-123; see docs/world/trials.
FEW_TRIALS = {"explore": 0.12 * 0.33, "explore_young": 0.5 * 0.33}

RIVALS = by_name(
    Arm("rule", FixedRule, note="look of the pit -> recipe, no learning"),
    Arm("alone", Learner, note="learns only from its own pots"),
    Arm("copy_rich", CopyTheRichest, note="repeats the richest person's last pot"),
    Arm("imitator", Imitator, note="one recipe and one number in the head"),
    Arm(
        "tablets",
        Learner,
        {"read_chance": 0.05, "read_young": 0.5, "write_chance": 0.1},
        note="learns from own pots and tablets",
    ),
    Arm(
        "both",
        Learner,
        {
            "watch_chance": 0.1,
            "watch_young": 0.4,
            "read_chance": 0.03,
            "read_young": 0.15,
            "write_chance": 0.03,
        },
        note="watches neighbours and uses tablets",
    ),
    Arm("watch", Learner, WATCHING, note="watches neighbours, as in the prototype"),
    Arm(
        "watch_few",
        Learner,
        {**WATCHING, **FEW_TRIALS},
        note="watches and seldom tries something new; the legal rival to beat",
    ),
    Arm("table", SharedTable, note="one shared table of averages", heavy=True),
    Arm("net", SharedNet, note="shared table and two small nets", heavy=True),
    Arm("net2", NetEnsemble, note="shared table and three larger nets", heavy=True),
)

# Not a rival: a watching village in which some cannot watch, to measure gate G5.
HERMITS = Arm(
    "hermits", Learner, {**WATCHING, "hermit_every": 8}, note="one in eight cannot watch"
)
