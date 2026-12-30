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

## Result: killed

One full run, seeds 1000 to 1015, 19.5 CPU minutes on a crowded machine (the plan asks for
about 15). No bug has been found since. Mean food, standard deviation over seeds:

| Culture | Food |
|---|---|
| everything known (upper bound) | 0.335 (0.014) |
| **library of elders' facts** | **0.304 (0.012)** |
| central pool, told of revolutions | 0.287 (0.004) |
| loom read by a Bayesian body | 0.282 (0.014) |
| **loom** | **0.235 (0.009)** |
| library of two elders, as large as a loom | 0.146 (0.009) |
| loom with a signed kernel | 0.141 (0.13) |
| recurrent net trained by gradient | 0.126 (0.030) |
| loom, where only / when only | 0.124 (0.012) / 0.095 (0.003) |
| solitary exact Bayes | 0.124 (0.009) |
| start from the elite's average | 0.107 (0.007) |
| rule in the genome | 0.041 (0.017) |
| no loom / loom of another world | 0.039 (0.005) / 0.033 (0.010) |

| Claim | Needed | Gain [95% interval] | Status |
|---|---|---|---|
| 1.3x solitary Bayes | log 0.262 | 0.643 [0.608, 0.679], 1.9x | supported |
| beats the elite's average facts | 0.02 | 0.127 [0.123, 0.132] | supported |
| **beats the library of facts** | 0.02 | **-0.070 [-0.076, -0.063]** | **refuted** |
| wrong loom keeps at most 25% of the gain | 0.25 | -3% [-6%, 0%] | supported |
| beats the recurrent net | 0.02 | 0.109 [0.095, 0.122] | supported |
| evolved trust | 0.5 | 0.864 [0.847, 0.880] | supported |
| evolved trust above drift (ours) | 0.2 | 0.368 [0.327, 0.409] | supported |
| 2x the food of wiped looms | log 0.693 | 0.952 [0.836, 1.068], 2.6x | supported |
| nonlinear: 1.2x solitary Bayes | log 0.182 | 0.626 [0.556, 0.695], 1.9x | supported |
| nonlinear: 1.2x the net without looms | log 0.182 | 1.940 [1.827, 2.052] | supported |
| **nonlinear: beats the linear loom (ours)** | 0.01 | **-0.019 [-0.022, -0.017]** | **refuted** |
| knowing when is needed | 0.02 | 0.111 [0.103, 0.118] | supported |
| knowing where is needed | 0.02 | 0.140 [0.135, 0.144] | supported |

### What killed it

**The premise is false in this world.** What an elder learned is useless on average, but not
to the one newborn whose garden is similar. Gardens differ in only two directions, so
among 64 remembered elders somebody is always close, and a newborn's own first meals tell
it who. Facts plus a choice made by private evidence carry the shared structure too.

The gap is partly the learner and partly the culture. With an equally strong Bayesian body
the loom still loses, by 0.022 [0.018, 0.027].

**The nonlinear version is not worth its network.** Its gain over solitary learners is real,
but the plain linear loom, which cannot see half of the worth, earns more (0.116 to 0.097).

### What held

- The recurrent net, the control the inventor feared, lost clearly: it only equals solitary
  Bayes. It is slow to recover after a revolution.
- The loom is a compact culture. It has 104 numbers; the library has about 3100. At equal
  size the loom wins, 0.235 to 0.146.
- Genes do adopt and feed the loom from zero. But drift alone brings mean trust to 0.50, so
  the inventor's threshold of 0.5 tested almost nothing; the margin over drift is what
  counts. With a cost on writing, trust is still 0.28 above drift, but food is only 0.018
  [0.009, 0.027] above it (0.097 to 0.079), and 2.0x wiped looms instead of 2.6x.
- The inventor was right about the kernel: with the signed update, 7 of 16 villages ended
  far below the others and 3 of them below zero. Tuning on 4 seeds had not shown it.

## Where the result would change

`diagnostics.py`, seeds 20 to 23, settings tuned for the base world only, no verdict.
Food:

| World | loom | loom, Bayesian body | library | solitary Bayes |
|---|---|---|---|---|
| base | 0.237 | 0.279 | 0.302 | 0.122 |
| 4 relevant cues | 0.173 | 0.238 | 0.259 | 0.129 |
| 8 relevant cues | 0.105 | 0.165 | 0.157 | 0.120 |
| 16 relevant cues | 0.075 | 0.128 | 0.117 | 0.127 |
| 8 lives per generation | 0.114 | 0.177 | 0.262 | 0.127 |
| revolution every 10 generations | 0.151 | 0.213 | 0.271 | 0.123 |
| 20 meals per life | 0.119 | 0.176 | 0.195 | 0.054 |

- Facts fade as gardens get more varied. At 8 relevant cues a loom with a Bayesian body may
  be level with the library or slightly ahead, but the loom as designed is then worse than
  learning alone.
- The library does not live from the delay it passes on: without it, 0.284.
- A loom that is given rank 4 in a world of 2 relevant cues: 0.214.
- In one era of 300 generations the recurrent net comes close to the loom, 0.241 to 0.278.
- The recurrent net trained on the true food scored 0.091, but with settings tuned for
  another training signal, so this is not an upper bound.

## What it does not show

- Nothing about the Kronos world: linear or two-cue gardens, white cues, one shared delay.
- The loom is told the number of relevant cues. The Bayesian arms are told the noise level.
- The library was only tried with a Bayesian body, and it assumes that memories are copied
  without error and for free. A cost per remembered number would favour the loom. That is a
  different claim, about compression, and would need its own frozen test.
- The recurrent net got 90 generations of 32 lives and a small search. A larger or
  pretrained net is not covered.
- The nonlinear net had more settings than the linear loom and the same 16 trials, and its
  best step size was near the edge of its range. Better settings may exist.

## Closest prior work

From the inventor's list, which rests on search summaries: Tripuraneni, Jin and Jordan
(arXiv 2002.11684) recover a shared subspace from many small tasks by the method of moments,
the statistics used here. Park and Oliva (1902.03356) and Flennerhag et al. (1909.00025) learn
a preconditioner with a central gradient. Cook et al. (2406.00392) accumulate skills over
generations. Heyes, *Cognitive Gadgets*, makes the conceptual claim that ways of learning are
inherited culturally. The RL^2 control follows Duan et al. (1611.02779).

## Reproduce

    python -m kronos_lab.experiments.zestrea.tune          # only arms missing from tuning.json
    python -m kronos_lab full zestrea                      # overwrites result.json
    python -m kronos_lab.experiments.zestrea.diagnostics
