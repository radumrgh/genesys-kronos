# Shared-Fate Mind

A self is an erasure code over cells that die together.

## The idea

The unit is a memory cell, not an agent. A cell stores the XOR of some knowledge
tables and a tag saying which. A *circle* is a set of 2 to 6 cells whose contents
XOR to zero, so any one lost member can be rebuilt. One rule picks partners for
every cell, inside and between heads. Imitation is the special case of a circle of
two. The rule is never told which cells will die together; it keeps a statistic of
which cells were lost in the same generation. A table that no head holds can still
be used if the heads that hold its parts meet (a council).

## The world (`world.py`)

12 heads with 6 cells each, 54 tables. Table m says which of 1024 plants are poison
during blight m. Three blights strike per generation, so a blight returns after about
18 generations while a cell lives about 11. Every eat-or-refuse decision reads real
bits. A village that cannot state the table refuses all plants, which is the best
blind policy (eating everything loses energy). An unknown blight is relearnt half of
the time, too late for that generation. Stakes differ between blights.

Score (`net`): share of the obtainable energy, minus 0.004 per message between heads,
over the second half of 300 generations. Repairs, copies and councils all pay.

| world | deaths per generation | use |
|---|---|---|
| target | one head, plus 1% of cells | the inventor's target regime |
| shifting | a pair of heads; pairs are redrawn every 60 generations | does the self move |
| roomy | as target, but 6 tables, so one head can hold all | the edge must vanish |

Deaths, blights, food, luck and tables are drawn before any arm acts.

## The mechanism as built (`mechanism.py`)

1. Shared fate: `R <- 0.96 R`, then `R[L,L] += 1` for the lost set L;
   `rho_ij = R_ij / min(R_ii + 0.5, R_jj + 0.5)`.
2. A predictor `q` gives the chance that a lost member of a circle can be rebuilt,
   from the maximum and mean rho, heads crossed, share of pairs in one skull, and
   circle size. It is a logistic regression trained on what happened to circles in
   training worlds, pooled over all cells, then frozen.
3. Every blank cell takes the circle, or the repair, with the highest
   `worth * (saved + horizon * q * protected) - talk * messages`, including the
   messages of later repairs. `protected` counts only value that the other circles of
   a cell would fail to rebuild. New circles are built greedily, partner by partner,
   over all cells.
4. Four redundant cells per generation may leave their circle for a better one (sleep).
5. A needed table is decoded by elimination over GF(2), and each head involved must speak.
6. The value of a table is the stake seen when its blight last struck.

Differences from the inventor's text:

- `is_mend`, `is_stay` and the number of unprotected partners are not inputs of `q`,
  because they cannot change whether a circle is repairable. They enter the utility.
- Virtual deaths are not used. Real losses gave thousands of labels, and virtual
  deaths drawn from R would have given the arm without R false labels.
- Newton's method replaces minibatches for the same logistic loss.
- The share of pairs in one skull is an input, as in the inventor's feature list. So
  the rule does know about skulls, and "bodies are inferred from losses" is only
  tested for pairs of heads, which no arm is told about.

Not built: tables as quantised adapters of a policy network (5d), corrupted cells and
liars (6). The central claim does not depend on them. Nothing here tests them.

## Arms

| arm | what it is |
|---|---|
| full | everything above, up to 5 partners |
| copy | same rule and learner, 1 partner (control A) |
| specialists | hand-written: keep plain tables, copy what is rare, valuable and held by a head with another fate (B) |
| blind | R is zero (C) |
| inside / outside | circles only within one skull (D) / only across skulls, without R (E) |
| storage_rule | hand-written code: mend first, else the least protected cells with the lowest rho (F) |
| no_memory | refuses all plants (G) |
| perfect_code | upper bound: never fails, one message per lost cell |
| no_value, no_council, no_sleep | full without that part, with the settings of full |

Control H (ample memory) is the roomy world.

## Tuning record

All on seeds below 1000. Each tuned arm got 12 settings, scored as mean `net` over the
target and shifting worlds with seeds 500 to 505 and 180 generations. Each arm with a
predictor got 5 training runs of 8 lives (seeds 100 to 143); evaluation seed s uses
predictor s mod 5. `memory.json` holds the predictors, the choice and all scores.

| arm | best score | choice |
|---|---|---|
| full | 0.728 | worth 0.4, horizon 0.3, hold 0 |
| blind | 0.717 | worth 0.8, horizon 0.3, hold 1 |
| outside | 0.685 | worth 0.2, horizon 0.3, hold 1 |
| inside | 0.164 | worth 0.2, horizon 0.3, hold 1 |
| copy | 0.712 | worth 0.05, horizon 0.3 |
| specialists | 0.718 | worth 0.25, spare 0.02 |
| storage_rule | 0.710 | 3 partners, 3 layers, restless |

Defects found and fixed on tuning seeds, before the claims were frozen:

- Protection was first counted as the number of circles, so copies piled up in one
  head and were called safe. Fixed for the shared rule and for both hand-written
  controls. This raised the controls as much as the idea.
- With `inside`, a cell of another head could repair a circle (also in the toy code).
- Training labels counted long-lived circles at every loss, and a double loss as one
  example although no member came back. The first complete tuning used those labels;
  the full arm scored 0.678 there, below copying (0.716) and the storage rule (0.710).
  After the fix all arms were trained and tuned again. The grid of the four coding arms
  moved from worth 0.1-0.4 to 0.2-0.8 at the same time, because the best value sat on its edge.
  So the coding arms had two rounds of tuning. The controls had two identical rounds.

Price of talk, target world, 8 tuning seeds (600 to 607), settings tuned at 0.004:

| talk | full | copy | specialists | storage_rule |
|---|---|---|---|---|
| 0.001 | 0.931 | 0.790 | 0.812 | 0.856 |
| 0.002 | 0.886 | 0.785 | 0.804 | 0.833 |
| 0.004 | 0.822 | 0.770 | 0.785 | 0.787 |
| 0.008 | 0.659 | 0.610 | 0.750 | 0.694 |
| 0.015 | 0.488 | 0.305 | 0.685 | 0.532 |

## Claims, fixed before the full run

`claims.json` holds the kill test: the inventor's thresholds, unchanged. "90% of the
full score" is written as a gap of 0.1. 20 seeds, from 1000.

Three side claims are fixed at the same time (`SIDE_CLAIMS`). They do not kill the
idea, because the inventor asked for a separate verdict on learning, but a failure
narrows what may be said: learning beats the storage rule by 0.03; at least 5% of
tables are known to the village and to no head; councils add 0.01.
