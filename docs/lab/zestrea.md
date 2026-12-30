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
