# Zestrea (the dowry)

Question: can culture transmit how to learn when what was learned is useless to others?

## The idea

An agent is born without a usable learning rule. The rule lives in an object that no
agent owns, the loom: **where** to be plastic (a basis `U` of cue space) and **when** to
assign credit (a kernel `kappa` over delays). A newborn reads it, learns its own garden
with it, and at death writes one step into it from the second moment of its evidence.
Private facts average to zero over lives; their second moment does not. So the loom
carries how to learn and, by construction, no fact.

## The world

48 cues, of which 2 directions matter. A meal acts on the body 0 to 7 ticks later. Which
directions and which delay are the same for everybody and are redrawn every 30
generations, unannounced. How the 2 directions matter is private to each life: 40 meals,
32 lives per generation, 90 generations. Score: mean true worth of the meals eaten, over
whole lives and all generations. Eating at random scores 0.

All random numbers of a life are fixed by (seed, generation), so every arm meets the same
cues, gardens, noise and exploration.

The nonlinear world gives half of a meal's variance to products of the two relevant
directions. That half is an even function: it has no correlation with any single cue.

## Mechanism as built

| Part | Where |
|---|---|
| Loom, rule, a life with a shaped learning step | `mechanism.py` |
| Genes for trust, writing, heresy, step; demes, one loom each; tournaments | `society.py` |
| One loom per layer for a plastic net with one hidden layer | `network.py` |
| Exact solitary Bayes, elite average, elder library, central pool, inborn rule | `controls.py` |
| Meta-trained recurrent net (RL^2 style) | `recurrent.py` |
| Arms, tuning ranges, metrics | `arms.py`, `tune.py`, `tuning.json` |

## What changed from the inventor's design

- **A stronger culture of facts was added, the elder library.** The inventor's version
  averages the elite, so private facts cancel. In the library a newborn keeps what each
  dead elder believed about its garden as a separate hypothesis and lets its own
  outcomes decide whose garden is like its own. It infers the delay and passes its belief
  about it on. It is told nothing the loom is not told.
- **The loom read by a Bayesian body** (`loom_bayes`) was added, because the library's
  readers are Bayesian and the loom's are not. Without it, a difference between loom and
  library could be a difference between learners.
- **A library of two elders** (`library_two`) holds 104 numbers, exactly as many as a loom.
- **A drift control for the genes** was added. Genes that start at zero and are clipped to
  a range move up by mutation alone, so a high mean trust proves nothing by itself.
- All four genes evolve. The inventor's prototype evolved trust and writing only.
- **The nonlinear network did not exist and was built.** The literal design hardly learned,
  even when it was handed the true directions and delay. Two additions made it work in
  that case: a newborn grows its innate wiring through `U_in`, and hidden activity is
  centred or whitened before birth, without using any meal. Tuning could refuse the first.
- As the inventor's second rule demands, the evidence of the hidden layer is computed with
  the innate wiring, not with the wiring shaped by the loom.

Left out: looms with a place that can be stolen or copied with noise; innate weights for
constants of the world (this world has none); the third tier (it failed in the inventor's
own tests); anything in `village_sim`. The kill test's first line asks for the real Kronos
world; this experiment only covers the lab world.

## Tuning record

Random search, 16 trials for every arm, each trial at full scale on seeds 0 to 3, scored
by mean food (the gene arms: food in the last two eras). Every trial is in `tuning.json`.
Two departures:

- `rl2` got 6 more trials, because its best learning rate was at the edge of its range.
  They raised it from 0.101 to 0.132. This favours the control.
- The first attempt to tune the library was stopped before any library result was
  recorded. An elder who had never eaten left a memory of 0/0, which poisoned later
  generations and would have made the control look bad. It has a test now.

Before tuning, ranges and the nonlinear network were set by eye on seeds 0 and 1.

| arm | trials | best mean food | chosen settings |
|---|---|---|---|
| loom | 16 | 0.243 | writing 0.16483, heresy 0.03034, step 0.57883 |
| loom_where_only | 16 | 0.125 | writing 0.13323, heresy 0.02531, step 0.48314 |
| loom_when_only | 16 | 0.099 | writing 0.47752, heresy 0.05394, step 1.12467 |
| loom_signed | 16 | 0.245 | writing 0.16483, heresy 0.03034, step 0.57883 |
| loom_shuffled | 16 | 0.045 | writing 0.08723, heresy 0.25074, step 0.48764 |
| loom_bayes | 16 | 0.291 | bonus 0.19463, writing 0.21408, heresy 0.16224 |
| solo | 16 | 0.041 | step 0.27031 |
| bayes | 16 | 0.132 | bonus 0.091 |
| elite | 16 | 0.112 | step 1.52957, keep 1.0 |
| library | 16 | 0.312 | spread 0.24109, keep 1.0, stranger 0.04433, bonus 0.5, memory 2 |
| library_two | 16 | 0.151 | spread 0.11347, keep 0.0625, stranger 0.42194, bonus 0.25, memory 1 |
| inborn | 16 | 0.061 | heresy 0.35228, step 0.95074, mutation 0.01981 |
| rl2 | 22 | 0.132 | signal predict, products True, updates 8, rate 0.03, decay 1.0, hidden 64, memory 8 |
| pool | 16 | 0.291 | heresy 0.00672, step 0.62537 |
| oracle | 16 | 0.346 | bonus 0.17195 |
| net_loom | 16 | 0.102 | gain 0.53172, step 0.32016, hidden_step 0.04614, balance centre, writing 1.50894, writing_when 0.17791, heresy 0.12191, grown True |
| net_linear_loom | 16 | 0.122 | writing 0.38868, heresy 0.07909, step 0.46259 |
| net_solo | 16 | 0.016 | gain 0.53172, step 0.32016, hidden_step 0.04614, balance centre |
| net_bayes | 16 | 0.058 | bonus 0.05464 |
| net_oracle | 16 | 0.263 | bonus 0.23637 |
| genes | 16 | 0.173 | mutation 0.03947, tournament 2, heresy 0.09016 |
| genes_paid | 16 | 0.102 | mutation 0.10222, tournament 5, heresy 0.08457 |
| genes_wiped | 16 | 0.055 | mutation 0.05169, tournament 3, heresy 0.08916 |
| genes_drift | 16 | 0.083 | mutation 0.11654, tournament 3, heresy 0.24862 |
| genes_frozen | 1 | 0.039 |  |

Total: 69 CPU min

`genes_frozen` has nothing to tune.

## Claims, fixed before the full run

They are in `claims.json`. Ratios are claimed on logarithms, with food below 0.005 counted
as 0.005. Thresholds are the inventor's; "matches or beats" became a minimum gain of 0.02
food, about 5% of the ceiling. Choices made where the kill test was open:

- The evolution claims use free writing, the condition the inventor's threshold was set
  in. `genes_paid` reports the same village when writing costs food.
- The best culture of facts means the library, not only the elite average.
- Three claims are ours and close holes in the kill test: trust must rise above drift, the
  net with looms must beat the plain linear loom in the nonlinear world, and each half of
  the loom must be worth 0.02.

Contrasts to report without a verdict: `loom_bayes` against `library` (equally strong
learners), `loom` against `library_two` (equally large objects), `loom_signed` against `loom`.

On the tuning seeds the library already beats the loom, 0.31 to 0.24. We expect the idea to
be killed by that claim, and run the test unchanged.
