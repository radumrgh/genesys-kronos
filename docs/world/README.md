# Working in the valley of Craft

`kronos_world` is the world of [DESIGN.md](DESIGN.md) as a package. With the same seed it gives the food of the
[frozen prototype](prototype/) to the last digit, for every arm; `tests/world/test_prototype.py` checks this. The parts
that the design rejected (distance, constitutions, rotting stores) are not in it.

## Run it

```bash
python -m kronos_world list                                        # the arms, and which break the physics
python -m kronos_world run watch --seed 5                          # one village, 10,000 ticks, about 10 seconds
python -m kronos_world compare imitator alone --seeds 100-107 --workers 2
python -m kronos_world gates --seeds 100-107 --workers 2           # G1 to G8; --heavy adds minutes per seed
```

`compare` always adds `watch`, the strongest rival that respects the physics. `--out runs.jsonl` keeps finished runs, so
that a long job can be stopped and repeated; a run is reused only if the code has not changed.

A score is `(food - random) / (oracle - random)` in the same valley, over ticks 4,000 to 10,000. Next to it stand the
opening score, the share of food that no body could hold, deaths from hunger, people and children. Intervals are 95% t
intervals, paired by seed. Valleys differ a lot: plan for 48 seeds. Tuning seeds are 100-107; never report on them.

## Write a mind

A mind is one object per person. It is made when the person arrives, gets only that person's own news, and is gone when
they die.

```python
from kronos_world.minds import Arm, PersonalMind, cook, watch
from kronos_world.recipes import instinct, tidy, vary
from kronos_world.run import run


class Follower(PersonalMind):
    """Cooks the best pot it has heard of, with a small change now and then."""

    watch_chance = 0.2                                  # a setting: an arm can change it

    def setup(self):
        self.best = None                                # (food, pit, recipe)

    def learn(self, news):                              # an own pot, a watched pot or a tablet
        if self.best is None or news.food > self.best[0]:
            self.best = (news.food, news.pit, tidy(news.recipe))

    def decide(self):                                   # called when this person is free
        cooks = self.eyes.neighbours_with_a_pot()
        if len(cooks) and self.random.random() < self.watch_chance:
            return watch(self.random.choice(cooks))
        place = self.best and self.eyes.open_place(self.best[1])
        if place is None:                               # nothing known, or that pit has closed
            self.best = None
            place = int(self.random.integers(self.eyes.open_pits))
            return cook(place, instinct(self.eyes.pit_look[place]).recipe)
        recipe = self.best[2]
        return cook(place, vary(recipe, self.random) if self.random.random() < 0.1 else recipe)


result = run(Arm("follower", Follower), seed=100, ticks=1500, warmup=500)
print(result["food"], result["hunger_deaths"])
```

A slightly better one, which generalises between pits, is in `tests/world/minds_for_tests.py`. Put the class in a module
and compare it from the command line: `python -m kronos_world compare my_module:Follower --seeds 100-107`.

**What it can see.** `self.eyes` answers only for what section 5 of the design calls visible: who is alive, busy, how old
and how well fed; the open pits, their number and look; which pit each person's last pot came from; which tablets stand;
and the durations and needs that everybody knows. Anything else raises `HiddenError`.

**Chance** comes from `self.random`, a stream of this person's own. With any other source, runs cannot be repeated.

**What passes between lives** goes through three hooks. It is plain numbers, so that it can be counted:

| | |
|---|---|
| `gift()` | what a parent hands to a child at birth, at most `gift_size` numbers |
| `testament()` | what a person leaves at death, at most `testament_size` numbers |
| `inherit(gift, testaments)` | called once for each newcomer, with the gift and the testaments that stand |

The stated sizes are 0 unless the class says otherwise, and more is refused. The village keeps the last
`testament_places` testaments in `Valley.estate`. Reports show how many numbers passed. The hooks take nobody's time:
that is an addition to the physics, and a claim made with them has to say so.

Python cannot stop two minds from sharing a global or a class attribute. Do not do it; a reviewer will look for it.

**A mind for the whole village** (`Mind`) decides for everybody from one object. The ported rivals need it because their
people share one random stream. A class that shares memory or looks at hidden state must say so in `breaks_physics`, which
every report prints.

## Make it an experiment

`kronos_lab.craft.craft_experiment` builds an experiment of the lab. It gives each experiment valleys of its own and adds
all legal rivals, `copy_rich` and `net2`. To leave one out, pass `without={"net2": "the reason"}`; the reason is then part
of the question that the report prints.

## Save and go on

```python
from kronos_world.run import Run

going = Run("watch", seed=5, warmup=100).advance(300)
going.save("half.run")
assert Run.resume("half.run").advance(100).fingerprint() == going.advance(100).fingerprint()
```

A saved run loads only known classes, and only under the code that wrote it.

## Things to know

- **The opening score differs from section 6 of the design.** That section says that it counts pits a village has never
  seen. The script behind its table also counted pits dug before tick 2,000, if they had given 1,200 pots by then: mostly
  the first pits, opened by people who knew nothing. Here only pits opened after tick 2,000 count. On the same 12 seeds
  (6000-6011), first 100 pots, with the recorded value reproduced exactly in all 60 runs:

  | | Section 6 | Only new pits |
  |---|---|---|
  | Fixed rule | 0.18 [0.14, 0.22] | 0.182 [0.141, 0.224] |
  | Alone | 0.31 [0.26, 0.35] | 0.316 [0.273, 0.358] |
  | Watching | 0.52 [0.45, 0.59] | 0.566 [0.485, 0.648] |
  | *Free shared table* | 0.48 [0.40, 0.55] | 0.484 [0.408, 0.559] |
  | *Told the principles, no memory* | 0.76 [0.70, 0.82] | 0.767 [0.706, 0.827] |

  Its conclusion stands and is clearer: a shared table opens a new pit worse than watching does, by 0.082 [0.039, 0.126].
- **A watcher can see an old pot with a new look.** The look that goes with a pot by the door is that of the last root its
  cook dug. While the cook is busy with a root from another pit, the pot's pit number is right and its look is not. This
  is how the prototype works, and every recorded number contains it.
- **The one-recipe imitator remembers a place, not a look,** once its pit has closed. This too is the prototype's.
