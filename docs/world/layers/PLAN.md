# Plan of the ceiling study, written before any arm was run

Question: how much food could each proposed layer be worth, if it were perfect? A perfect layer reads things no person can see.
Its gain is an upper limit, not a result. World: frozen prototype, stage `base`, 10,000 ticks, scored over ticks 4,000-10,000,
0 = random, 1 = oracle. Everything is added to the frozen watcher; with all switches off the mind equals it bit for bit (`check.py`).

## The proposals merged

Three designs, 22 layers. They are these ten things:

| Layer | In the proposals | Simple rival | Perfect version |
|---|---|---|---|
| 1 Memory of recipes | Recipe memory; Episodes | the watcher's averages | a tasted recipe has its true worth at that pit (`recall`) |
| 2 Pit sense | Pit picture; Pit sense; Pit sense | look of the pit | the hidden condition is known (`pit=true`). Without principles: every remembered recipe has its true worth at every open pit (`transfer`); a weaker form compares pits by their hidden condition (`kernel`) |
| 3 Principles (with sleep) | Principles; Sleep; Principles | none; or what is common to all valleys | the truth (`princ`, look only, ordinary search) |
| 4 Imagination (search) | Imagination, three times | the same model ranks variations of known recipes | full search over all recipes, for this pit |
| 5 Trial chooser | Trial chooser; blind variation | random small variation at a fixed rate | the truly best of 20 variations (`trial`); the truth speaks in half or a quarter of trials; or only the moment is perfect (`when`) |
| 6 Attention to others | Attention; Reading others | best fed of six | the truly best pot in the village (`who`); the same read without error and with its true worth (`sight`) |
| 7 Self-doubt | Self-doubt; Judge; Doubt | fixed mix of promise and taste | of memory's offer, the head's offer and the mix, the truly best is cooked |
| 8a Legacy of recipes | none proposes it as main, all as rival | newborn knows nothing | newborn knows every pot the village ate that can still help |
| 8b Legacy of principles | Legacy; Ancestry; Testament | principles from one life's pots | principles fitted to all of a village's pots |
| 9 Experiment for the village | Curiosity; Experiment | the village's normal diet | cannot be made perfect cheaply. Bracket: 2,000 random pots free of charge, and the true principles |

Layers 4 and 7 mean nothing without a model of recipes, so they have no "alone" number. Neither has 9.

## Arms

A, 24 seeds. The watcher plus one perfect layer: recall, transfer, kernel, who, sight, trial, trial50, trial25, when, legacy, princ, princ_search.

B, 24 seeds. If principles cannot be had. All perfect layers that need none (transfer, sight, trial, legacy), then one removed at a time;
the same once more without the perfect trial, because knowing which trial is good is already most of what principles would tell.

C, 12 seeds. Everything perfect except that the principles are fitted, by a fitter told their form, to a village's first 15,000 pots.
One removed at a time. With true principles and the true pit the mind is the oracle by definition, and all else is worth nothing.

D, 12 seeds. An ordinary stack somebody could build (fitted principles, a guess about the pit from own news, a book of about 150 recipes,
fixed trust, the watcher's watching and trials), then one layer made perfect at a time.

E, 12 seeds. The ordinary stack with one layer replaced by its simple rival. These are not upper limits. They say whether the ordinary form of a layer earns anything.

F, 12 seeds. The ordinary stack with principles 0%, 15%, 30% and 60% wrong; perfect self-doubt at 30% and 60%; and, with true principles, one ordinary layer removed at a time.

Seeds: tuning 100-107. Report 14000-14023, or the first 12 of them. Tuned before the report, on tuning seeds only: the fixed trust
(1, 3, 10 pots) and the trial rate (1, 1/3, 0 of the watcher's) of the ordinary stack.

## Rule

A layer is **not worth building now** if its perfect version adds less than 0.03 on the mean both alone and in a stack (B, C or D).
If the upper end of the interval is also below 0.03, that is firm; otherwise it is only likely. Arms are many, so a single interval just clear of 0 is weak.

## What I expect

| Layer | Alone | In a stack |
|---|---|---|
| recall | 0.00 to 0.03 | 0.00 |
| transfer / kernel | 0.15 / 0.03 | 0.05 in B |
| who / sight | 0.02 / 0.05 | 0.01 |
| trial / 50% / 25% / when | 0.20 / 0.15 / 0.10 / 0.08 | 0.10 in B, 0.02 in C and D |
| legacy of recipes | 0.02 | 0.00 |
| principles | 0.12, with full search 0.18 | 0.10 over B; 0.15 in D |
| pit condition | needs a model | 0.10 |
| search | needs a model | 0.03 |
| self-doubt | needs a model | 0.05 in D, 0.15 with principles 60% wrong |
| legacy of principles | needs a model | 0.20 (E: one life against a village) |
| experiment for the village | needs a model | 0.03 from free pots |

Most likely to die: legacy of recipes, attention, perfect memory. Most likely to matter: principles with their passing on, and pit sense.

## Changes made on tuning seeds, before any report seed was run

1. **Perfect pit sense under fitted principles.** The fitted numbers predict food fairly well but are far from the true numbers
   (seed 100: as far as plain instinct is), so the true hidden condition would be read wrongly. Perfect pit sense is therefore the imagined
   roots that best explain the true food of 150 recipes at that pit, under the principles held. With true principles it stays the true condition.
2. **Trials.** With a head, separate random trials do not pay, so the ordinary stack has none (setting `tr`; see `tuning.jsonl`). The perfect trial
   chooser therefore gets its own rate, the watcher's. In E the arm "trials" is the ordinary stack with random trials at a third of that rate.
3. **Speed.** A person thinks a pit over again when something was eaten or seen there, when it is new, and otherwise one time in five.
4. The two "principles alone" arms use the tuned settings of the head too.
5. `kernel` and `O_recall` are weaker forms of `transfer`. If time runs short they are dropped first, then B goes from 24 to 12 seeds. Machines are shared; the seed order
   is fixed (14000 upward), and all arms of a seed are finished before the next seed starts, so stopping early cannot favour an arm.

**Settings frozen:** trust 3 pots, no separate random trials (7 tuning seeds, 100-106; 5 for the other values. Tuning was cut short: trust makes no
visible difference between 1 and 10 pots, and no trials beat a third of the watcher's rate by 0.036). An earlier smoke run used seed 100.

## Change of engine, made after one report seed of the Python mind had been seen (14000)

The Python runs would have needed about 8 hours next to the other work on this machine. World and mind were therefore compiled (`fast.c`). The rules are
the same, valley facts come from the prototype's own code, only the random numbers of daily life differ. On the recorded seeds 6000-6023 it
gives the prototype's scores: watcher 0.579 against 0.584 (difference -0.004 [-0.021, 0.013]), alone 0.329 against 0.329. Arms with a head are compared
with the Python mind in `check_fast.py`. The compiled mind thinks about every pit before every pot, so change 3 above no longer applies.
What this allows, fixed before the full run: **all arms on all 24 seeds 14000-14023, two runs per seed averaged.** Arms, settings and the rule stay as they were.
If a verdict hangs on an interval that crosses 0.03, the arms concerned may be extended to seeds 14024-14047; this will be said in the table.

## Group G, added after seed 14000 had been seen

The perfect trial chooser as planned was not perfect: it cooks the best of 20 variations even when that is worse than what the person already does. In
the full stack C it therefore costs food. Group G repeats the two stacks with trials that are cooked only when truly better (`R2`, `C2`), one layer removed
at a time, adds the arm "nobody watches at all" to both, and fills the table principles x pit sense (`X_...`). Same seeds, two runs each. The planned arms are reported as they are.
**The removal numbers used for the rule are those of R2 and C2**, because R and C are not the best stacks.

**Second change to group G, after a look at 7 seeds of the planned arms.** The recipe legacy as planned hands over every pot with full weight, and it lowers the
ordinary stack by about 0.1. Thousands of pots from closed pits that look alike then outvote the principles. So that the layer is not judged by this fault, group G uses a legacy in
which no inherited recipe counts for more than ten pots, and two arms pass on only recipes (capped) or only beliefs about pits. No verdict changed because of this look; G had not started.

**Third addition to G, after one test run on seed 14000.** With perfect copying and trials that are cooked only when better, the whole village can settle on one local best; the same stack without watching did far
better (0.97 against 0.69). `R3_...` therefore removes one layer at a time from the stack without watching as well.

## Group H, added after A-F were complete on all 24 seeds

The gap between principles from one life and from a whole village is the largest effect in the study. Three arms ask how many pots the principles must rest on (the first 500, 1,500 and 5,000
of the village), one whether perfect self-doubt saves principles drawn from one life. Expected: 1,500 pots about level with the watcher, 5,000 clearly above it.
