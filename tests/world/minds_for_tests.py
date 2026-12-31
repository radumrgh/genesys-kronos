"""Small minds that show what the contract can carry. They are examples, not rivals."""

import numpy as np

from kronos_world.minds import PersonalMind, cook, watch
from kronos_world.recipes import instinct, recipe_number, tidy, vary
from kronos_world.valley import ATE


class LittleWatcher(PersonalMind):
    """Remembers pots; repeats the recipe that did best at pits that look like this one."""

    watch_chance = 0.1
    watch_chance_young = 0.5

    def setup(self):
        self.recipes = {}  # recipe number -> (place in the lists below, recipe)
        self.pots = []  # (recipe's place, pit, look, look, weight, food)

    def learn(self, news):
        recipe = tidy(news.recipe)
        which, _ = self.recipes.setdefault(recipe_number(recipe), (len(self.recipes), recipe))
        self.pots.append((which, news.pit, *news.look, 1 if news.how == ATE else 0.6, news.food))

    def decide(self):
        eyes, random = self.eyes, self.random
        young = eyes.my_age < 150
        cooks = eyes.neighbours_with_a_pot()
        if len(cooks) and random.random() < (
            self.watch_chance_young if young else self.watch_chance
        ):
            few = random.choice(cooks, min(6, len(cooks)), replace=False)
            return watch(few[eyes.energy[few].argmax()])
        pots = np.array(self.pots).T if self.pots else None
        options = [self.best_at(place, pots) for place in range(eyes.open_pits)]
        _, place, recipe = max(options, key=lambda option: option[0])
        if random.random() < 0.12 + 0.5 * 0.5 ** (eyes.my_age / 180):
            recipe = vary(recipe, random)
        return cook(place, recipe)

    def best_at(self, place, pots):
        """(food per tick, place, recipe)"""
        look = self.eyes.pit_look[place]
        born_with = instinct(look)
        ticks = self.eyes.gather_ticks + 1
        best = (born_with.food / (ticks + born_with.steps), place, born_with.recipe)
        if pots is None:
            return best
        which, pit, first, second, weight, food = pots
        alike = 0.35 * np.exp(-((first - look[0]) ** 2 + (second - look[1]) ** 2) / 0.5)
        counts = weight * np.where(pit == self.eyes.pit_number[place], 1, alike)
        which = which.astype(int)
        recipes = [recipe for _, recipe in self.recipes.values()]
        steps = (np.array(recipes) >= 0).sum(1)
        # A little doubt, so that one lucky pot at another pit does not decide.
        expected = (np.bincount(which, counts * food) + 0.012) / (np.bincount(which, counts) + 0.2)
        rate = expected / (ticks + steps)
        top = rate.argmax()
        return max(best, (rate[top], place, recipes[top]), key=lambda option: option[0])


class Heir(LittleWatcher):
    """Hands its age to a child and leaves its age and energy at death."""

    gift_size = 1
    testament_size = 2
    testament_places = 3

    def setup(self):
        super().setup()
        self.inherited = None

    def gift(self):
        return [self.eyes.my_age]

    def inherit(self, gift, testaments):
        self.inherited = (gift, testaments)

    def testament(self):
        return [self.eyes.my_age, self.eyes.my_energy]
