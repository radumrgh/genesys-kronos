# The testament

Question: can a small object made of the dead's beliefs carry how to learn, better than a
library that carries what they knew?

**Answer: yes, in this world. All eight frozen claims are supported.** Two things must be
said next to that:

- **The testament is empirical Bayes under another name.** A central statistician who fits
  the same quantity from all raw data does equally well. What the testament adds is not
  learning power. It gets there with one life at a time and 104 numbers.
- **The advantage over the library is small**: 0.011 food where facts expire, not the 0.030
  of the lead. Most of that lead came from a library that could not change elder in mid-life.

The independent review below upholds the verdict and narrows its meaning: a library whose
readers may blend elders does as well, and the testament loses where facts are partly common.

## The idea

Each elder dies with a belief about its own garden. The belief is useless to others, but the
directions in which the dead's gardens lie, and how long meals take to act, are common. The
testament keeps only that: the second moment of the beliefs cut to 2 directions (48 x 2) and
votes on 8 delays, 104 numbers. No elder can be read back from it.

- **Birth.** A newborn reads the object as a Bayesian prior and weighs it, at even odds,
  against its inborn prior that every direction matters. So it can refuse the object.
- **Death.** An elder reads the object once more, as it is at that moment, and works out what
  its life says. It lets the object fade a little, erases a further part if it came to doubt
  the object, and adds its belief. Then the next elder dies.
- **Size is confidence.** Object and votes are counts of evidence. A doubted object becomes
  young, learns fast again, and is read with more care.

The world is Zestrea's, imported unchanged (`docs/lab/zestrea.md`): 48 cues, 2 relevant
directions and one delay shared by all and redrawn every 30 generations, a private garden per
life, 40 meals, 32 lives per generation. Three versions: **base** (90 generations),
**expiry** (the garden is redrawn in mid-life, 60 generations), **colour** (cue variances
1/rank, 60 generations). Score: mean true worth of the meals eaten.

## As built

| Part | Where |
|---|---|
| The body that every Bayesian arm shares | `body.py` |
| Object, reading, last words, writing | `mechanism.py` |
| Library, statistician, solitary Bayes, oracle | `controls.py` |
| Arms, worlds, ranges | `arms.py` |
| Search; threshold rule and power; diagnostics | `tune.py`, `power.py`, `diagnostics.py` |

**One body for all.** It is exact Bayes over prior, delay, elder and, in the expiry world,
the moment since when the present garden holds (change-point detection on every fourth tick;
hypotheses below 1e-4 are dropped). Cultures therefore differ only in what they pass on. The
two old looms keep their own bodies.

**The library** is stronger than Zestrea's in three ways: its readers can change elder at any
time, an elder who knew two gardens leaves two memories, and the dying consult the library
once more, as the testament's dying do. The first is what the reviewer missed. On tuning seeds
it lifts the library in the expiry world from 0.130 to 0.228 (seeds 20 to 23,
other settings not searched again).

**The main arm writes one death at a time.** Pooling a generation is only a reference arm. A
test checks that the object after i deaths does not depend on who dies later.

### What changed while building, on tuning seeds

1. Elders who judged their life by the narrow prior of a newborn only confirmed the object, and
   the object settled too low. They now work out their garden with a more open mind
   (`candour`), but still judge by the narrow reading whether the object is false.
2. The search only offered true objects and so chose trusting newborns. A false object then cost
   0.013 to 0.018, above the limit fixed before. The limit stayed. Newborns were set to even
   odds in all worlds, which costs 0.002 to 0.003 food and brings the loss to 0.003 to 0.007
   (`refusal.json`).
3. The loss at a revolution was measured on too few lives to decide its claim. Eight extra
   cohorts now meet each revolution. They are scored and leave no trace.

## Tuning record

Seeds 0 to 2, two eras. Every arm got 16 random trials and 8 steps around its best, in every
world where it appears. The testament, the library and the statistician got 8 more. All trials
are in `tuning.json`, 140 CPU minutes. Design choices used seeds 20 to 25 before that.

| world | arm | trials | best food | chosen |
|---|---|---|---|---|
| base | testament | 32 | 0.336 | bonus 0.196, caution 0.222, candour 0.611, stranger 0.0253, inertia 0.0292, doubt 0.742 |
| base | testament_pooled | 24 | 0.336 | bonus 0.213, caution 0.272, candour 0.729, stranger 0.0628, inertia 0.037, doubt 0.107 |
| base | delay_only | 24 | 0.151 | bonus 0.242, stranger 0.0965, inertia 0.0302 |
| base | library | 32 | 0.324 | spread 0.125, candour 0.351, stranger 0.0799, bonus 0.488, memory 2 |
| base | library_two | 24 | 0.161 | spread 0.0838, candour 0.363, stranger 0.5, bonus 0.267 |
| base | statistician | 32 | 0.332 | bonus 0.194, heresy 0.0833, candour 0.59, stranger 0.231, window 3 |
| base | loom | 24 | 0.250 | writing 0.5, heresy 0.0247, step 0.562 |
| base | loom_bayes | 24 | 0.299 | bonus 0.0732, writing 0.349, heresy 0.247 |
| base | bayes | 24 | 0.130 | bonus 0.102 |
| base | oracle | 24 | 0.347 | bonus 0.134 |
| base | testament_no_doubt | 24 | 0.330 | bonus 0.134, caution 0.371, candour 0.321, stranger 0.199, inertia 0.0711 |
| base | testament_no_reread | 24 | 0.331 | bonus 0.182, caution 0.293, candour 0.46, stranger 0.112, inertia 0.0528, doubt 0.103 |
| base | testament_means | 24 | 0.336 | bonus 0.167, caution 0.381, candour 0.683, stranger 0.0618, inertia 0.0272, doubt 0.918 |
| expiry | testament | 32 | 0.257 | bonus 0.233, caution 0.159, candour 0.64, stranger 0.079, inertia 0.0305, doubt 0.423, hazard 0.233 |
| expiry | testament_pooled | 24 | 0.251 | bonus 0.321, caution 0.413, candour 0.476, stranger 0.093, inertia 0.0525, doubt 0.111, hazard 0.228 |
| expiry | library | 32 | 0.243 | spread 0.044, candour 0.62, stranger 0.0322, bonus 1.44, memory 1, hazard 0.101 |
| expiry | statistician | 32 | 0.243 | bonus 0.194, heresy 0.0415, candour 0.505, stranger 0.187, window 3, hazard 0.0397 |
| expiry | loom | 24 | 0.137 | writing 0.438, heresy 0.0198, step 0.835 |
| expiry | loom_bayes | 24 | 0.193 | bonus 0.122, writing 0.379, heresy 0.0913, fade 0.95 |
| expiry | bayes | 24 | 0.068 | bonus 0.0612, hazard 0.268 |
| expiry | oracle | 24 | 0.272 | bonus 0.148, hazard 0.26 |
| colour | testament | 32 | 0.314 | bonus 0.0963, caution 0.319, candour 0.464, stranger 0.0819, inertia 0.0406, doubt 0.936 |
| colour | testament_pooled | 24 | 0.311 | bonus 0.217, caution 0.34, candour 0.346, stranger 0.0712, inertia 0.0322, doubt 0.0986 |
| colour | library | 32 | 0.302 | spread 0.152, candour 0.439, stranger 0.0537, bonus 0.655, memory 2 |
| colour | statistician | 32 | 0.305 | bonus 0.283, heresy 0.0265, candour 0.57, stranger 0.0718, window 2 |
| colour | loom | 24 | 0.138 | writing 0.138, heresy 0.228, step 0.302 |
| colour | loom_bayes | 24 | 0.206 | bonus 0.495, writing 0.186, heresy 0.3 |
| colour | bayes | 24 | 0.166 | bonus 0.159 |
| colour | oracle | 24 | 0.327 | bonus 0.177 |

In the runs every testament arm uses `stranger` 0.5 instead of the value found. The old looms'
`writing` in the base world and the smallest library's `stranger` ended at the edge of their
ranges.

## Claims, fixed before the full run

The rule in `power.py` was committed before any arm was tuned (6020642). First sketches of the
testament and the library on seeds 0 and 20 to 25 had been seen by then. The room is what
knowing everything (directions and delay, not when a garden expires) adds to an opponent,
measured on seeds 100 to 107 with the same body.

- To beat an opponent: take a quarter of its room. Less is not worth replacing a mechanism.
- Not worse than the library: lose at most a fifth of the library's room.
- A false object: cost at most a twentieth of what a true one could give a solitary body.
- Recovery: in generations 5 to 9 after a revolution, 90% of the settled food.

The room to the library was 0.029 (expiry) and 0.024 (base). The forecast on the same seeds gave
half-widths of 0.0005 to 0.007 at 16 seeds and a chance of support close to 1 for all claims, so
the test could decide every one of them. We expected the idea to survive.

`claims.json` was committed alone (see the log), then the run started. The contract numbers full
runs from 1000; the worlds behind them are seeds **6000 to 6015**, recorded as `world_seed`. The
review of another experiment, with another world, once used the numbers 6000 to 6199.

## Result: survived

One run, 16 seeds, 29.6 CPU minutes.

| Claim | Needed | Gain [95% interval] | Status |
|---|---|---|---|
| Facts expire in mid-life: beats the library | 0.008 | 0.0113 [0.0105, 0.0121] | supported |
| Base: not worse than the library, 1/30 of its memory | -0.004 | 0.0100 [0.0095, 0.0105] | supported |
| Base: beats a library of the same memory | 0.047 | 0.171 [0.168, 0.174] | supported |
| Colour: beats learning alone | 0.037 | 0.138 [0.132, 0.144] | supported |
| Colour: not worse than the library | -0.004 | 0.0094 [0.0089, 0.0099] | supported |
| A dead truth, at the moment of a revolution | -0.010 | -0.0057 [-0.0073, -0.0041] | supported |
| An object from another world (base) | -0.010 | -0.0049 [-0.0056, -0.0042] | supported |
| Food back at 90%, generations 5 to 9 | 0.90 | 1.008 [0.996, 1.020] | supported |

Mean food (standard deviation over seeds):

| Culture | Numbers passed on | base | expiry | colour |
|---|---|---|---|---|
| everything known | - | 0.337 (0.016) | 0.254 (0.031) | 0.335 (0.030) |
| **testament, one death at a time** | 104 | **0.324 (0.016)** | **0.236 (0.030)** | **0.321 (0.030)** |
| testament, a generation at once | 104 | 0.323 (0.016) | 0.231 (0.029) | 0.316 (0.030) |
| statistician, too few sweeps (see below) | all raw data | 0.322 (0.016) | 0.226 (0.029) | 0.314 (0.030) |
| library | about 3100 | 0.314 (0.016) | 0.225 (0.030) | 0.311 (0.030) |
| old loom, Bayesian body | 104 | 0.287 (0.014) | 0.177 (0.021) | 0.221 (0.037) |
| old loom | 104 | 0.244 (0.006) | 0.133 (0.011) | 0.155 (0.036) |
| library of two elders | 104 | 0.153 (0.012) | | |
| the delay alone | 8 | 0.146 (0.008) | | |
| solitary Bayes | 0 | 0.126 (0.008) | 0.062 (0.011) | 0.183 (0.035) |
| testament of another world | 104 | 0.121 (0.009) | | |

- The testament takes about 40% of what was left between the library and knowing everything, in
  each world (0.42, 0.39, 0.41).
- One death at a time is not worse than pooling. It is better by 0.0007 to 0.005, though pooling
  had 8 fewer trials.
- With coloured cues the old loom again fell below learning alone. The testament did not.

### How fast it recovers

Food after a revolution, by generations of 32 deaths:

| | 0 | 1 | 2 | 3 | 4 | 5 | settled |
|---|---|---|---|---|---|---|---|
| testament | 0.119 | 0.312 | 0.323 | 0.332 | 0.323 | 0.326 | 0.331 |
| statistician | 0.115 | 0.326 | 0.329 | 0.334 | 0.323 | 0.324 | 0.328 |
| library | 0.107 | 0.240 | 0.290 | 0.312 | 0.307 | 0.316 | 0.325 |
| testament without doubt | 0.118 | 0.171 | 0.291 | 0.324 | 0.321 | 0.326 | 0.331 |
| testament, no second reading | 0.119 | 0.271 | 0.286 | 0.311 | 0.310 | 0.318 | 0.331 |
| solitary Bayes | 0.125 | 0.131 | 0.126 | 0.132 | 0.119 | 0.123 | 0.125 |

**After 32 deaths newborns are back at 94% of the settled food.** The library needs about 96.
The generation born at the revolution loses 0.006 against learning alone.

### Which parts carry weight

Loss when a part is removed, base world, each version tuned for itself:

| Removed | Loss over all generations | Loss one generation after a revolution |
|---|---|---|
| doubt erases | 0.0039 [0.0037, 0.0042] | 0.141 [0.133, 0.150] |
| second reading at death | 0.0043 [0.0039, 0.0047] | 0.041 [0.037, 0.045] |
| what an elder could not find out | **-0.0003 [-0.0005, -0.0001]** | - |

Both working parts only buy speed of recovery. **The third is useless here**: writing down the
uncertainty of a belief adds nothing, and the mechanism is simpler without it.

## How much of this is ordinary statistics? All of the learning

What the testament does has a textbook description: online expectation maximisation for a low-rank
prior covariance, which is empirical Bayes, with forgetting that speeds up when the data
contradict the estimate.

In the frozen run the central statistician trails by 0.0018 (base), 0.0105 (expiry) and 0.0065
(colour). **This gap is not evidence for the testament.** I had fixed the statistician at 4 sweeps
of its iteration and never tuned that number, nor offered it an archive beyond 3 generations.
After the full run it got both, chosen on seeds 100 to 103 and compared on seeds 200 to 207, 60
generations (`posthoc.json`):

| World | archive, sweeps | statistician | testament | library | testament against statistician |
|---|---|---|---|---|---|
| base | 8 generations, 12 | 0.3261 | 0.3244 | 0.3146 | -0.0017 [-0.0022, -0.0012] |
| expiry | 5 generations, 30 | 0.2333 | 0.2356 | 0.2238 | +0.0023 [+0.0006, +0.0040] |
| colour | 5 generations, 30 | 0.3304 | 0.3287 | 0.3186 | -0.0017 [-0.0024, -0.0010] |

So:

- The statistician reaches the same food, within 0.0025 either way, and beats the library by 0.010
  to 0.012. The whole gain over the library is there without a testament.
- What the testament adds is the way there: no office, no archive (the statistician keeps every
  meal of 5 to 8 generations, over 300 000 numbers), no moment when a generation pools anything.
- The lesson for the lab is therefore about what to pass on (a prior over tasks, not facts), and
  not about a new way of learning.

## Where it breaks

`diagnostics.py`, seeds 20 to 23, settings of the base world, no verdict. Food:

| World | testament | statistician (4 sweeps) | library | solitary | oracle |
|---|---|---|---|---|---|
| base | 0.325 | 0.323 | 0.315 | 0.126 | 0.338 |
| 4 relevant directions | **0.256 (sd 0.058)** | 0.297 | 0.256 | 0.127 | 0.323 |
| 8 relevant directions | **0.138** | 0.209 | 0.153 | 0.123 | 0.277 |
| revolution every 10 generations | 0.309 | 0.309 | 0.288 | 0.125 | 0.340 |
| 8 lives per generation | 0.312 | 0.297 | 0.273 | 0.123 | 0.338 |
| 20 meals | 0.258 | 0.241 | 0.217 | 0.064 | 0.282 |
| one birth after every death | 0.327 | | 0.313 | 0.125 | 0.339 |

- **The doubt trap.** With 4 relevant directions one village in four stayed near 0.17 for all 60
  generations. A young object is weak, so its readers doubt it, and their doubt keeps it young.
  Setting `doubt` to 0.2 instead of 0.74 gives 0.304 there, 0.204 with 8 directions, and 0.324
  in the base world. Found after the result; a next version should start from it.
- **It must hold enough directions.** An object of rank 2 in a world of 4 earns 0.157, far below
  the library. Too many do no harm: rank 4 in a world of 2 earns 0.324. The library needs no such
  number.
- **The body must know that facts can expire.** In the expiry world a testament read by a body
  that cannot notice earns 0.068, below the library's 0.130.
- A false object costs 0.007 in the expiry world and 0.005 with coloured cues (`refusal.json`).

## What it does not show

- Nothing about the Kronos world: linear gardens, one delay, a body that is told the noise level.
- The body is an exact Bayesian. Whether a cheaper learner can use the object is not tested.
- Lives in a generation run side by side. Only the diagnostics have one birth per death.
- A revolution redraws everything at once. Slow drift and partial change were not tried.
- Copying is free and exact for all cultures, and no one lies when writing.
- Whether reading and writing would evolve was not asked here.
- The settings of the three worlds differ. One village facing all three was not tested.
- The library was made as strong as I could. A library that also learned the shared directions
  would be a testament with an archive.

## Closest prior work

Online expectation maximisation (Cappe and Moulines, 2009); empirical Bayes for a prior shared by
many bandit tasks (Jiang and Zhu, arXiv 2510.26284); sequences of linear bandits with a shared
subspace (Duong, Wang and Zhang, 2501.13390, and 2612.02637, which reduces it to online principal
components); Bayesian change-point detection (Adams and MacKay, 0710.3742). The arXiv entries on
bandits are taken from Zestrea's review, the others from memory. The mathematics is not new.

## Independent review

Written by someone who did not build the experiment. **The verdict "survived" is right. The
small object is not what beats the library: the way newborns and the dying read is.** A library
with the same memories and that way of reading does as well. What is left for the testament is
its size, 104 numbers instead of about 3600.

**History.** The threshold rule was committed before tuning (6020642), `claims.json` alone in
a1aea15, the result in f82dbf2; nothing else changed between those two. All recorded tuning,
power and later seeds are below 1000. `claims.json` was committed once.

**Reproduction.** Through `run()` on seeds 7000 to 7009, all arms: all eight claims are supported
again (`review_reproduction.json`). Expiry against the library +0.0108 [0.0095, 0.0121], base
+0.0103 [0.0097, 0.0109], colour +0.0093 [0.0084, 0.0101].

### Claims that tested little

`who_else_passes` puts every other arm in the contender's place, on the numbers of the full run.

- **The recovery claim could not fail.** All 13 other arms pass it, also solitary Bayes, which
  inherits nothing. Each arm is compared with its own settled food. The evidence for fast
  recovery is the table "How fast it recovers", which was not a claim.
- "Beats a library of the same memory" is passed by the old loom, which Zestrea killed.
- "Beats learning alone" with coloured cues was known from the lead (0.307 against 0.183).
- The real test is the expiry claim: only the oracle passes it too. The two claims "not worse than
  the library" and the two about false objects could also have failed.

### Leaks

- **The rank is told** to the testament, the statistician and the oracle, not to the library. It
  does not matter if the object is large enough: told 8 where 2 is true, the testament changes by
  -0.0005 (base), +0.0011 (expiry) and -0.0022 (colour), and still beats the library.
- **When a garden can expire** is on a grid of every fourth meal, and the true moment, meal 20, lies
  on it. All Bayesian arms share the grid. With three gardens, expiring off it (meals 14 and 27) and
  nothing tuned again, the testament still leads the library, by 0.022 [0.021, 0.023].
- Noise level and number of delays are told to every Bayesian arm. We found no other leak and no
  bug that changes a number.

### Stronger control: a library whose readers may blend

`BlendingLibrary` in `review.py` keeps whole memories, like the library. A newborn may expect a
garden near one elder's, or anywhere the elders' gardens spread together. The dying may take
doubted elders off the shelf. It is **never told how many directions matter**. It had the
testament's budget (32 trials, seeds 0 to 2) and was committed before any fresh seed (d9ddd2b);
the rule was: it explains the lead away if it is not worse than the testament by more than 0.004.
Food on seeds 7000 to 7009, 60 generations:

| | base | expiry | colour |
|---|---|---|---|
| everything known | 0.339 | 0.259 | 0.341 |
| testament, as frozen (even odds) | 0.3257 | 0.2412 | 0.3278 |
| testament, odds as tuned | 0.3284 | 0.2437 | 0.3295 |
| **blending library, odds as tuned** | 0.3268 | 0.2433 | 0.3266 |
| blending library, even odds | 0.3246 | 0.2386 | 0.3231 |
| library | 0.3156 | 0.2303 | 0.3185 |
| blending against library | +0.011 [0.011, 0.012] | +0.013 [0.012, 0.014] | +0.008 [0.007, 0.009] |
| blending against testament as frozen | +0.0012 [0.0007, 0.0016] | +0.0021 [0.0006, 0.0036] | -0.0012 [-0.0018, -0.0005] |

- By the rule, the lead is explained away in all three worlds.
- With equal odds on both sides the testament is slightly ahead: by 0.0005 to 0.003 as tuned (the
  expiry interval includes zero), by 0.001 to 0.005 at even odds. At even odds the rule holds only
  in the base world. The row "odds as tuned" for the testament was added after the first scores.
- So 104 numbers lose nothing against whole memories here. That is a result about compression.
  "Beliefs about how to learn beat facts" is not: the same facts, read together, do as well.

### Worlds the author did not try, every arm tuned again

24 trials for every arm in every world, settings committed before scoring. The testament could
choose its odds, and rank 2 or 4 in the first two worlds.

| World | testament | library | blending | solitary | told | testament against library |
|---|---|---|---|---|---|---|
| a quarter of the dead tell the same lie | 0.315 | 0.304 | 0.313 | 0.125 | 0.339 | +0.011 [0.010, 0.012] |
| two peoples, each with its own plane | 0.302 | 0.295 | **0.306** | 0.126 | 0.340 | +0.007 [0.006, 0.007] |
| **half of every garden common to all** | **0.327** | 0.349 | **0.353** | 0.126 | 0.340 | **-0.021 [-0.026, -0.017]** |
| 8 relevant directions | 0.257 | 0.194 | 0.258 | 0.123 | 0.284 | +0.063 [0.061, 0.065] |
| 2 deaths between births | **0.310** | 0.271 | 0.307 | 0.127 | 0.339 | +0.039 [0.036, 0.041] |

"Told" knows directions and delay but not what gardens have in common, so it is no upper bound in
the third world.

- **Where facts are partly worth passing on, the testament loses.** It keeps a second moment and no
  mean, so it cannot say "this is good", only "this matters". Both libraries can. A mean would
  cost 48 more numbers; that is not tested.
- **The defeat with 8 directions, reported above, was a matter of settings.** Tuned again, the
  testament beats the library by the widest margin of all.
- Few deaths suit it best, as its author claimed.
- The blending library is never more than 0.003 behind the testament, and ahead where the world is
  not one plane around zero.

### A hole: one loud liar

Both libraries cut each memory to length one. The testament adds whatever a dying elder writes. If
one death in 32 claims ten times the certainty anyone can have (nothing tuned again), it falls to
0.259, **below the library's 0.315**. `CappedTestament` counts a belief as one garden at most: 0.325
in that world, and no change in the honest one (+0.0000 [-0.0001, 0.0001]). The frozen mechanism
was left as it is. A next version needs this line.

### Closest work

From search summaries only; arXiv could not be opened from here. The nearest is missing above:
Bilaj, Dhouib and Maghsudi, *Meta Learning in Bandits within Shared Affine Subspaces* (AISTATS 2024,
https://proceedings.mlr.press/v238/bilaj24a.html): tasks near a shared low-dimensional subspace,
learned by online principal components from task to task and used by Thompson sampling. "Affine"
means that it also has the mean that the testament lacks. Next: Jiang and Zhu (2510.26284), a prior
covariance shared by bandits, by empirical Bayes; Meta-Thompson sampling (2102.06129), learning
an unknown prior from task to task. We found nothing with an ownerless object that the dying write.
The learning is not new.

    python -m kronos_lab.experiments.testament.review tune     # skips what review.json holds
    python -m kronos_lab.experiments.testament.review score
    python -m kronos_lab.experiments.testament.review table

## Reproduce

    python -m kronos_lab.experiments.testament.tune            # skips what tuning.json holds
    python -m kronos_lab.experiments.testament.tune more
    python -m kronos_lab.experiments.testament.tune refusal
    python -m kronos_lab.experiments.testament.power
    python -m kronos_lab full testament                        # overwrites result.json
    python -m kronos_lab.experiments.testament.diagnostics
    python -m kronos_lab.experiments.testament.diagnostics statistician
