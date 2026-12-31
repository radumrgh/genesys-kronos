# Principles without their form

Question: can a learner that is not told the form of the hidden process pick up the principles of a
valley from what its village eats?

**Answer: undecided.** Three claims were frozen. Two are supported, the third is open.

| Claim, at 15,000 village pots | Gain | 95% interval | Needed | |
|---|---|---|---|---|
| The learner scores at least 0.30 | 0.577 | 0.526 to 0.628 | 0.30 | supported |
| A village teaches it more than one lonely life | 0.192 | 0.138 to 0.245 | 0 | supported |
| It beats a book of the best average recipes | 0.061 | 0.030 to 0.093 | 0.05 | undecided |

So the kill rule of the design document (section 12) does not kill the idea. That says less than it
seems to:

- **A book of recipes passes the kill rule too.** It scores 0.516, and gains 0.187 from a village
  over one life. The rule cannot tell principles from stored recipes. Only the third claim can, and
  it is open.
- **The learner is better than the book, by a little.** The gain is above zero, but we cannot say
  that it reaches the 0.05 we asked for.
- **We did not see understanding.** The learner cooks only recipes that somebody already ate. It is
  better at choosing among them for a pit it has never seen. When it may choose from all
  271,453 recipes it gains nothing, and the recurrent net gets worse.
- **Little is lost by not knowing the form.** Villagers who were told the equations and the average
  valley, and fitted the rest to the same pots, do no better than the learner. The true principles
  score 0.692. This suggests that what is missing is knowledge of this valley, more than of the form.

The learner is a Gaussian process: recipes that share treatments, order and amounts, at pits that
look alike, should give alike. It knows nothing about steps or hidden conditions.

## All arms

48 unseen valleys (seeds 1000 to 1047). Score: 0 is random cooking, 1 is the best recipe at every
pit. *Opening* is the share of the best food in the first 100 pots at pits opened after the lesson
ended. *Fresh* asks the plan directly about 24 pits nobody has seen. *Promise* is promised food over
received food. Intervals are 95%.

| Arm | Score | Opening | Fresh | Promise |
|---|---|---|---|---|
| true principles | 0.692 [0.650, 0.735] | 0.748 | 0.738 | 1.40 |
| watching village | 0.606 [0.575, 0.636] | 0.555 | | |
| **neighbours (the contender)** | **0.577 [0.526, 0.628]** | 0.653 | 0.632 | 0.79 |
| told the form, only eaten recipes | 0.556 [0.497, 0.616] | 0.624 | 0.626 | 1.53 |
| small_state (hinted) | 0.545 [0.491, 0.599] | 0.623 | 0.603 | 1.06 |
| features | 0.542 [0.488, 0.597] | 0.635 | 0.593 | 1.13 |
| form_only (told the equations) | 0.541 [0.487, 0.596] | 0.623 | 0.594 | 0.94 |
| recurrent | 0.540 [0.483, 0.596] | 0.618 | 0.580 | 1.30 |
| recipe book (the control) | 0.516 [0.461, 0.570] | 0.612 | 0.583 | 1.45 |
| told the form | 0.497 [0.422, 0.572] | 0.598 | 0.582 | 2.05 |
| neighbours, 1,500 pots | 0.432 [0.367, 0.496] | 0.535 | 0.523 | 0.84 |
| regimes | 0.428 [0.376, 0.480] | 0.526 | 0.518 | 1.62 |
| neighbours, one life | 0.385 [0.320, 0.451] | 0.481 | 0.464 | 0.87 |
| recipe book, one life | 0.329 [0.265, 0.393] | 0.436 | 0.402 | 1.01 |
| fixed rule | 0.105 [0.070, 0.139] | 0.261 | | |

Paired differences in score. Only the claims above were frozen; these are descriptions, and
nothing was corrected for their number.

| Difference | Score | Fresh |
|---|---|---|
| neighbours - recipe book | 0.061 [0.030, 0.093] | 0.048 [0.024, 0.073] |
| neighbours - recipe book, one life each | 0.056 [0.030, 0.083] | 0.061 [0.038, 0.084] |
| features - recipe book | 0.027 [0.006, 0.048] | 0.010 [-0.001, 0.022] |
| recurrent - recipe book | 0.024 [-0.014, 0.062] | -0.003 [-0.025, 0.019] |
| small_state - recipe book | 0.030 [-0.002, 0.061] | 0.019 [-0.001, 0.040] |
| form_only - recipe book | 0.026 [-0.009, 0.060] | 0.011 [-0.012, 0.033] |
| told - recipe book | -0.018 [-0.090, 0.053] | -0.002 [-0.042, 0.039] |
| told, eaten recipes - neighbours | -0.021 [-0.062, 0.021] | -0.006 [-0.034, 0.021] |
| true principles - neighbours | 0.115 [0.075, 0.156] | 0.106 [0.077, 0.135] |
| watching village - neighbours | 0.029 [-0.014, 0.071] | |

At newly opened pits, villagers with the learned plan do better than the watching village (opening
0.099 higher [0.064, 0.134]). Over the whole period they do not.

## What each learner is told

A lesson is a list of pots: look of the pit, recipe, food. 15,000 village pots hold 7 to 16 pits
(median 11) and 155 to 1,276 different recipes (median 644). After the lesson villagers remember no single pit; they
only see its look.

| Learner | What it is told without being asked |
|---|---|
| neighbours | Which counts describe a recipe (treatments, order, amounts), and that likeness counts |
| features | The same counts, and their products with the look |
| regimes | The same counts; there are regimes, and within one everything adds up |
| recurrent | A pot has a condition that treatments change in turn; a treatment acts alike at every step |
| small_state, **hinted** | The condition is four numbers, two start as the look, a stronger dose pushes further |
| form_only, **told** | The exact equations, with every number unknown |
| told, **told more** | The equations, the average valley, how far valleys stray from it, where pits lie |

The first four may be the contender. The other three are references.

**The planner.** A learner promises too much for the recipe it likes best, because it picks its own
luckiest error. There are two guards: *caution* takes off some of the disagreement within the
ensemble, and *reach* limits how far a recipe may be from one that somebody ate. The best trial
of every learner had reach 0. Even the learner that was told the form loses 0.059 [0.001, 0.118] when it may
cook anything.

**Allowed to invent.** Measured after the result, on seeds 100 to 111, with the quick stand-in for the
village (`diagnostics.py`). The learners' cells are the best of four cautions, which flatters them against the book.

| | Only eaten recipes | One change away | All recipes | Recipe book |
|---|---|---|---|---|
| neighbours | 0.669 | 0.675 | 0.671 | 0.618 |
| recurrent | 0.629 | 0.606 | 0.570 | 0.618 |

## How the contender was chosen

The rule in `power.py` was committed before any learner was tuned (819d2a5): the best mean score on
tuning seeds; the third threshold is a quarter of the room between recipe book and true principles, at
least 0.05. The room was 0.145 on seeds 100 to 111, so the threshold is 0.05.

| | First search, seeds 0 to 7 | Second, seeds 0 to 31 |
|---|---|---|
| neighbours | 0.506 (24 trials) | **0.561** (24 trials) |
| recurrent | 0.566 (32) | 0.550 (settings kept) |
| features | 0.484 (24) | 0.536 (settings kept) |
| regimes | 0.422 (24) | |
| recipe book | 0.449 (32) | 0.513 (24) |
| small_state | 0.524 (12) | |
| form_only | 0.478 (13) | |

Trials that fell far behind after four seeds were stopped. These are scores of the quick stand-in, and
the best of many trials, so they flatter.

### What a reader should know

1. **The search was repeated once.** By the first search the contender was the recurrent net. On the
   power seeds it was level with the recipe book (0.592 against 0.597; `power_first.json`). Then we
   searched again on more valleys, tried blends with the book, and the contender became
   `neighbours`. This was before the freeze and touched no seed above 999. The rule, the claims and the
   threshold formula stayed. The control was searched again too.
2. **The second search was not equal for all.** The two quick learners got 24 new trials. The nets
   kept their settings, because fitting them again is slow. `regimes`, `small_state` and `form_only`
   were not in it. The differences between learners are therefore not a fair ranking.
3. **An open third claim was expected.** On the power seeds the gain over the book was 0.052, right
   at the threshold. The forecast gave a chance of 0.03 of deciding it with 48 seeds, the most the rule
   allows. Moving the threshold was not an option.
4. **The full run was spread over processes** that filled one cache (`spread.py`, and a small script
   that worked through the same seeds from the other end). One code version, each arm once per seed. So
   `cpu_seconds` in `result.json` (0.4) is only the judging. The runs took 1.9 CPU hours.

## Dropped: a mind prepared on other valleys

A net was fitted on 800 other valleys (seeds 200 to 999), as instinct would be, and then saw only the
pots of its own valley. It was tuned (12 trials) and compared on seeds 0 to 31, best of 15 ways to
use it:

- blended half and half with the recipe book: 0.581, which is 0.020 (standard error 0.015) above `neighbours`
  and 0.068 (0.019) above the book;
- alone: 0.531, which is 0.030 below `neighbours`.

Its own rule, written before it was scored, asks for 0.05 above the contender. That was out of sight,
so no claim was frozen and no unseen seed was used. The code and the record are in commit 04419e4.
This is a tuning result, not a verdict on inborn knowledge.

## What this means for the world

- Memory of recipes gets a village most of the way here. Principles are worth at most 0.177
  [0.133, 0.220] on top of the book, and only for someone who has them exactly.
- For later experiments the recipe book is the rival to beat, not the fixed rule.
- To ask about understanding directly, the test needs pits or goals for which no eaten recipe is good.
  This is a suggestion; nothing here tested it.

## Reproduce

    export PRINCIPLES_CACHE=some/folder OMP_NUM_THREADS=1
    python -m kronos_lab.experiments.principles.tune ARM           # first search
    python -m kronos_lab.experiments.principles.tune more ARM
    python -m kronos_lab.experiments.principles.tune second
    python -m kronos_lab.experiments.principles.power neighbours   # overwrites power.json
    python -m kronos_lab.experiments.principles.spread principles 0 2   # and 1 2, side by side
    python -m kronos_lab full principles                           # overwrites result.json
    python -m kronos_lab.experiments.principles.diagnostics neighbours
