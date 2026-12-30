# Case Law: a program library whose source code is stored nowhere

Package: `kronos_lab/experiments/case_law`. Tests: `tests/lab/test_case_law.py`.

## The idea

A culture inherits no code and no weights. Each word of the village keeps a docket: six
public input-to-ruling cases. Every newborn re-synthesises its words from those cases. In
sleep the village reads its own dockets the way a stranger would, asks the living carriers
to rule where the reading goes wrong, and swaps that case for one the others imply. Only
food can overrule a precedent.

The inventor's toy had one kind of brain. The control he called most dangerous, a written
archive with a translator in a village of incompatible brains, had never been run.

## The world

- A material is a state of four registers modulo six. It becomes food after a pipeline of
  about 12 state-dependent steps. There are 16 pipelines, cut into 10 to 17 words.
- 20 villagers, 35% deaths per generation, 80 generations. A brain holds 8 instructions, or
  4 words if it is neural. A childhood costs at most 6,000 program evaluations.
- Half of the villagers are symbolic: each has a random 80% of 20 instructions and searches
  for a program. Half are neural.
- At generations 20, 35, 50 and 65 one word changes its right meaning by one edit.
- Each call is heard with probability 0.98. The metric is the mean share of correct harvests
  over generations 40 to 79.

Every random fact of the world is drawn before any arm acts, so arms differ only in culture.

## The mechanism as built

| Part of the design | Here |
|---|---|
| Docket, childhood synthesis, quorum of five | built (`mechanism.py`) |
| Sleep: dream a misreading, ask 48 call-site inputs, 60% majority, evict only an implied case | built |
| Overruling by food | built, with one change (below) |
| Neural villagers | built (`prior.py`) |
| Split, merge and coin words | left out: the claims are about keeping a library, not growing one |
| Learned jurist that orders the search (K5) | left out: it only speeds up symbolic search, and the design says to drop it, not the idea, if it fails |
| Neural deviants | left out: only symbolic carriers try new readings, in every arm |

**Neural villagers.** A lineage has a private random hidden layer of 512 units, and four
lineages exist. Before founding it dreams 6,000 random programs of one to four instructions
and trains one linear readout per behaviour and register by least squares. It is never told
which words the village uses, and about 18% of the dreams are withheld from it to check that it
generalises. To read a docket it attends over its habits by how well they predict the cases,
then makes the smallest weight change that fits the cases it still gets wrong. A word is the
resulting weight matrix. In another lineage's brain that matrix is right on under 10% of
states (tested), so neither code nor weights can cross. From 6 random cases such a brain is
right on 91% of inputs, from 48 on 98%, and on never-dreamt behaviours 88% and 97%.

This is not the DeepSets and GRU design of the inventor. End-to-end networks of that kind
reached about 30% after two CPU minutes here and were dropped for cost. The settings were
chosen for reading accuracy on random programs, before any arm was compared.

**One change to overruling, for every arm.** In the toy a deviant was judged on one pipeline.
Here that let wrong words win by cancelling another error, and law decayed even in a still
world (harvest about 0.39 on two tuning seeds). Now a deviant must also pay over all the
pipelines that use the word (about 0.8 on the same seeds). Witnesses learn a deviant from
what it did, never from its code.

## Arms

| Arm | What it is |
|---|---|
| `case_law` | the full mechanism |
| `random_case` | same trigger, questions and compute, but a random case is admitted |
| `frozen` | no dreams and no overruling after generation 10 |
| `no_overruling` | dreams go on, food never amends a docket |
| `one_voice` | one carrier answers instead of a quorum |
| `fossil`, `fossil_x1.5` | random founding cases kept for ever, 6 or 9 of them; food may amend them |
| `apprentice` | no chosen cases: each newborn asks the living 48 questions, as many as sleep asks; the last six answers survive extinction. Added here, not in the design |
| `archive` | the code of every word on file. Bodies that can run it copy it. Others are taught by the filed program: 200 questions for a symbolic body, every state for a neural one |
| `oracle` | every carrier always right: the upper bound |
| `reactive` | eat raw, or after the best single action |

The toy's archive never made old carriers relearn an amended word, while case law did. That
favoured case law. Here both do.

## Tuning record

Six settings per family, seeds 100 to 105, harvest in the turning world (`tune.py`).
Ablations inherit the settings of `case_law`.

| family | settings | harvest |
|---|---|---|
| case_law | default | 0.708 +- 0.035 |
| case_law | majority: 0.8 | 0.696 +- 0.032 |
| case_law | readers: 1 | 0.531 +- 0.082 |
| case_law | dreams: 3 | 0.486 +- 0.079 |
| case_law | amendments: 3 | 0.696 +- 0.048 |
| case_law | dreams: 3, amendments: 3 | 0.539 +- 0.105 |
| random_case | default | 0.765 +- 0.032 |
| random_case | majority: 0.8 | 0.701 +- 0.052 |
| random_case | readers: 1 | 0.589 +- 0.114 |
| random_case | dreams: 3 | 0.668 +- 0.057 |
| random_case | amendments: 3 | 0.710 +- 0.044 |
| random_case | dreams: 3, amendments: 3 | 0.667 +- 0.026 |
| fossil | amendments: 1, anywhere: False | 0.756 +- 0.017 |
| fossil | amendments: 1, anywhere: True | 0.722 +- 0.017 |
| fossil | amendments: 3, anywhere: False | 0.730 +- 0.026 |
| fossil | amendments: 3, anywhere: True | 0.690 +- 0.016 |
| fossil | amendments: 6, anywhere: False | 0.644 +- 0.055 |
| fossil | amendments: 6, anywhere: True | 0.607 +- 0.045 |
| apprentice | anywhere: False | 0.163 +- 0.064 |
| apprentice | anywhere: False, agreed: 0.6 | 0.252 +- 0.063 |
| apprentice | anywhere: False, pooled: True | 0.277 +- 0.059 |
| apprentice | anywhere: True | 0.348 +- 0.068 |
| apprentice | anywhere: True, agreed: 0.6 | 0.429 +- 0.080 |
| apprentice | anywhere: True, pooled: True | 0.323 +- 0.060 |
| archive | questions: 32, close_enough: 0.8 | 0.778 +- 0.020 |
| archive | questions: 32, close_enough: 0.95 | 0.783 +- 0.022 |
| archive | questions: 32, close_enough: 1.0 | 0.783 +- 0.022 |
| archive | questions: 200, close_enough: 0.8 | 0.816 +- 0.029 |
| archive | questions: 200, close_enough: 0.95 | 0.816 +- 0.029 |
| archive | questions: 200, close_enough: 1.0 | 0.816 +- 0.029 |

Chosen: `case_law` and `random_case` default (6 cases, majority 0.6, 3 readers, 1 dream, 1
amendment); `fossil` 1 amendment from the call site; `apprentice` anywhere with agreement
0.6; `archive` 200 questions, 0.95.

## Claims, frozen before the full run

Thresholds are the inventor's. K0 and the apprentice claim are additions: the design gave no
number for "neural agents can learn a word", so 0.90 was set before that metric was seen.
"Match" in K1 with 1.5x memory is read as a gain not above zero. Recovery is measured
against the level before the first season, because against the level just before each change
a village that never recovers would look healthy.

After tuning, before the full run, the author expected K1 (random cases) and K2 to fail.
