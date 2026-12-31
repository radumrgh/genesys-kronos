# Principles without their form

Question: can a learner that is not told the form of the hidden process pick up the principles of a
valley from what its village eats?

**Answer: undecided.** Three claims were frozen. Two are supported, the third is open.

> The [independent review](#independent-review) keeps this verdict and adds the answer to the open claim: a
> better kept book of recipes comes within 0.05 of the learner. It also corrects two readings below, on
> choosing by the look of a pit and on the worth of knowing the form.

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

## Independent review

Written by someone who did not build the experiment. **"Undecided" is the right verdict on the frozen
claims. In substance the third claim does not hold: storing recipes with a little more care explains the
lead of 0.05 that was asked for.** On 96 fresh valleys (seeds 2000 to 2095) the contender beats such a
book by 0.013 [-0.011, 0.037]. Nothing here shows that a learner came to hold principles.

**History.** The order in git is as reported: threshold rule 819d2a5, contender and power a02b622,
`claims.json` alone 1572374, result 56d6a0e. The code of the freeze has the fingerprint 6c2da74c5a45,
and all 720 held-out runs in the author's cache carry it. The first file of any kind for a seed above
999 is 22 seconds younger than the freeze. The prepared net saw seeds 200 to 999 only. Its tuning
numbers are as reported.

### Reproduction

| Arm, fresh seeds | Score | At pits outside the lesson | Valleys |
|---|---|---|---|
| **true principles, careful plan** (new) | 0.697 [0.657, 0.736] | 0.734 [0.696, 0.773] | 48 |
| true principles | 0.681 [0.635, 0.727] | 0.702 [0.657, 0.747] | 48 |
| watching village | 0.591 [0.554, 0.628] | 0.618 [0.587, 0.650] | 48 |
| **told the form, careful plan** (new) | 0.584 [0.546, 0.621] | 0.593 [0.553, 0.633] | 96 |
| neighbours, the contender | 0.548 [0.507, 0.588] | 0.543 [0.500, 0.586] | 96 |
| **stored recipes** (new) | 0.535 [0.499, 0.570] | 0.534 [0.495, 0.573] | 96 |
| recipe book | 0.519 [0.483, 0.554] | 0.508 [0.465, 0.550] | 96 |
| told the form, only eaten recipes | 0.513 [0.444, 0.583] | 0.537 [0.470, 0.605] | 48 |
| told the form | 0.445 [0.372, 0.517] | 0.493 [0.420, 0.566] | 48 |
| neighbours, one life | 0.324 [0.262, 0.386] | 0.333 [0.272, 0.394] | 48 |
| recipe book, one life | 0.302 [0.243, 0.361] | 0.327 [0.261, 0.392] | 48 |
| fixed rule | 0.079 [0.055, 0.103] | 0.088 [0.065, 0.112] | 48 |

The second column is the same valley with pits numbered from 300, so that no scored pit was in the
lesson.

| Claim, by the author's rule | Fresh seeds | With his 48 seeds |
|---|---|---|
| at least 0.30 | 0.548 [0.507, 0.588], supported | 0.557 [0.526, 0.589] |
| more than one life | 0.194 [0.133, 0.255], supported | |
| 0.05 over his recipe book | 0.029 [0.003, 0.055], undecided | 0.040 [0.020, 0.060], undecided |

The lead over the book is real and about half as large on new valleys as on the author's. Villagers who
watch each other score 0.072 [0.022, 0.122] above the contender here; the author had 0.029 [-0.014,
0.071]. They still open new pits worse, by 0.109 [0.078, 0.140].

### A better kept book

The author's book counts pots. A recipe cooked 3,000 times at one pit then looks proven everywhere.
`Stored` (`review.py`) also knows which pit each pot came from, and that a second pit says more than a
second pot. No recipe says anything about another one, so it holds no likeness and no principle. It got
the contender's search: 24 trials on seeds 0 to 7, 24 on seeds 0 to 31, ten guards. The code and the
meaning of each outcome were committed before any trial (e9c0d72), its settings before any fresh seed
(258cb8d).

| Contender minus stored recipes | Score | 24 unseen pits asked directly (*fresh*) |
|---|---|---|
| 96 fresh seeds | 0.013 [-0.011, 0.037] | 0.032 [0.016, 0.049] |
| with the author's 48 | 0.019 [0.001, 0.037] | 0.041 [0.027, 0.054] |

By the rule written beforehand: the whole interval lies below 0.05, so stored recipes explain the lead
that was asked for, and it reaches 0, so the main measure shows nothing beyond them. The other side:
*fresh*, which counts every pit alike, does show a small gain from likeness between recipes. It is not
worth 0.05 to a village.

### Two readings to correct

**"Better at choosing for a pit it has never seen."** Hardly. At 24 new pits the contender cooks 2.6
different recipes on average, and only one in 23% of valleys. Made blind to the look it loses 0.014
[-0.003, 0.032] in score and 0.018 [0.006, 0.029] at *fresh*. It mostly finds one or two recipes that do
well all over the valley. Someone with the true principles uses 7.8 recipes at those pits, and with a
single one for the whole valley falls 0.145 [0.078, 0.213] behind himself (24 valleys).

**"Little is lost by not knowing the form."** That came from a weak reference: one fit, planned as if it
were certain. Six fits that disagree where the pots say little, averaged over what cannot be seen and
kept to eaten recipes, do better: 0.036 [0.010, 0.062] over the contender and 0.049 [0.021, 0.077] over
stored recipes, both on 96 valleys. So the form is worth something. The true principles, planned with
the same care, are still 0.136 [0.094, 0.179] ahead of it, so most of what is missing is knowledge of
this valley, as the author says. Care also lifts that reference, by 0.015 [-0.010, 0.041] in score and
by 0.032 [0.005, 0.059] at pits outside the lesson: "at most 0.177 on top of the book" is a little too
low.

### More pots, and a more varied diet

32 fresh valleys (2000 to 2031), each learner tuned again for each village (12 trials, seeds 0 to 15).
In the varied village half of all pots vary a recipe, instead of about an eighth (more while young).
Scores at pits outside the lesson, because 30,000 pots last until tick 6,200 and so come from the very
pits that `score` counts.

| | 15,000 pots | 30,000 pots | 15,000 varied pots |
|---|---|---|---|
| neighbours | 0.526 | 0.615 | 0.508 |
| stored recipes | 0.520 | 0.603 | 0.537 |
| recipe book | 0.508 | 0.523 | 0.530 |
| told the form, careful plan | 0.597 | 0.606 | 0.618 |
| neighbours - stored | 0.006 [-0.047, 0.060] | 0.012 [-0.035, 0.060] | -0.029 [-0.096, 0.037] |

Twice the pots help both kinds alike (0.089 and 0.083). That is more recipes proven at more pits, and
the gap between them does not open. A varied diet does not help the contender; at *fresh* it is even
0.061 [0.023, 0.099] behind stored recipes. It helps nobody to invent: free to cook any recipe (12
tuning seeds, cautions 0.5 and 1), the contender picked plans of equal worth in 23 of 24 cases with the
varied lesson and in all 24 with 30,000 pots. So "it gains nothing from all recipes" means that it does
not try new ones, not that they failed. For those told the form, new recipes cost 0.064 [0.005, 0.123]
(24 valleys). With the true principles they pay: 0.050 [0.019, 0.081] (48 valleys). **So a new recipe is
a sign of understanding in this world, but a small one, and no learner here shows it.**

### Leaks

None that matters.

- With the hidden process, its constants and the shared part locked away, every unprepared learner, the
  book and the planner still run (test). Villagers see only the look. True physics is used for scoring
  and in the quick forecast of the search.
- The learners are handed the true luck of a pot (0.2) and bounds just outside the true range of food.
  With luck estimated from the lesson and no bounds the contender loses 0.001 (standard error 0.004; 32
  tuning seeds).
- The villagers whose pots are the lesson are born with the prototype's instinct, which holds something
  of the shared part. In lessons from villagers without it the contender does as well: +0.011 (0.021).

### A better learner?

The verdict is not a kill, so this was one short try on seeds 0 to 31. `Fitted` finds out in each valley
which treatments and which places make recipes alike. It got 0.553 and 0.547 with two amounts of
freedom, against 0.561 for the contender. The mean of contender and stored recipes got 0.540 (a scratch
script, not kept). Neither went to fresh seeds. This is no proof that no learner can do it.

### Changed on the way

- The first search for 30,000 pots was stopped after 17 trials and made again at pits outside the
  lesson. The author's quick forecast rewarded recognising the scored pits. No fresh seed was involved.
- The contender, the two books and the careful plan got all 96 fresh valleys, the other arms fewer, to
  save time. Interim numbers were looked at. No arm was stopped or extended because of them, except
  `truth_averaged`, which was added to the fresh run to settle a sentence here.

### Not done

- `features`, `recurrent`, `regimes`, `small_state` and `form_only` were not run on fresh seeds.
- The one-life arms use settings tuned on 15,000 pots, so the second claim is easier than it looks. They
  were not tuned again.
- Twelve trials for the two new villages are few. The tuned caution of the contender there may be off.
- The prepared net was only checked in its records.

### For what comes next

The rival to beat is `stored`, not the author's book, and the gain asked for should be read against it.
To ask about principles more sharply, a new recipe must be worth more than the 0.05 it is worth here
even to someone who knows them exactly.

    python -m kronos_lab.experiments.principles.review table          # all numbers, from review.json
    python -m kronos_lab.experiments.principles.review handed "range(32)"
    python -m kronos_lab.experiments.principles.review invent varied15000 "range(12)"
