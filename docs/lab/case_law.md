# Case Law: a program library whose source code is stored nowhere

Package: `kronos_lab/experiments/case_law`. Tests: `tests/lab/test_case_law.py`.

**Verdict: killed.** Random founding cases and a written archive both did better than
disputed cases. Two parts of the idea held up: networks can learn a word from six cases, and
a law that food can amend beats a frozen one.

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
world (harvest 0.39 on tuning seeds 0 and 1). Now a deviant must also pay over all the
pipelines that use the word (0.73 on seeds 0 to 2). Witnesses learn a deviant from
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

## Result

One full run, seeds 1000 to 1015, 858 CPU seconds. Gains are paired by seed.

| claim | status | gain | 95% interval | needed |
|---|---|---|---|---|
| K0 networks can read the law (still world, absolute) | supported | 0.955 | 0.936 to 0.974 | 0.90 |
| K1 against random cases kept for ever | **refuted** | -0.081 | -0.166 to 0.005 | 0.10 |
| K1 against a random case, same trigger | **refuted** | -0.071 | -0.167 to 0.024 | 0.10 |
| K1 against random cases, 1.5x memory | undecided | -0.085 | -0.174 to 0.005 | 0 |
| K1 against asking the living as often | undecided | 0.161 | 0.072 to 0.250 | 0.10 |
| K2 against written code and translator | **refuted** | -0.169 | -0.255 to -0.084 | 0.05 |
| K3 against a law frozen at generation 10 | supported | 0.119 | 0.056 to 0.181 | 0.05 |
| K4 recovery (absolute) | undecided | 0.826 | 0.742 to 0.911 | 0.80 |
| K6 reactive harvest (absolute, a maximum) | supported | 0.036 | 0.027 to 0.044 | 0.10 |

| arm | harvest, turning world | harvest, still world | recovery | neural right per call | symbolic right per call |
|---|---|---|---|---|---|
| oracle | 0.892 | | 1.00 | 1.00 | 1.00 |
| archive | 0.767 | 0.888 | 0.91 | 0.92 | 0.94 |
| fossil_x1.5 | 0.682 | | 0.93 | 0.90 | 0.91 |
| fossil | 0.678 | 0.819 | 0.93 | 0.90 | 0.91 |
| random_case | 0.669 | 0.819 | 0.90 | 0.88 | 0.90 |
| one_voice | 0.626 | | 0.88 | 0.88 | 0.91 |
| **case_law** | 0.598 | 0.796 | 0.83 | 0.86 | 0.92 |
| frozen | 0.479 | | 0.67 | 0.82 | 0.79 |
| apprentice | 0.437 | 0.635 | 0.62 | 0.80 | 0.83 |
| no_overruling | 0.313 | | 0.50 | 0.77 | 0.88 |
| reactive | 0.036 | | | | |

### What the numbers say

Everything in this section was looked at after the verdict and is exploratory.

- **Dreaming misreadings did not help.** Its gain over the same docket left alone was
  negative, though the interval just includes zero. The K3 result is not a win for dreams:
  `fossil`, which never dreams but can be amended by food, beats the frozen law by more
  (0.199, 0.132 to 0.266) than `case_law` does.
- **Overruling by food is the part that works.** Without it case law loses 0.285 (0.215 to
  0.356), on 16 seeds of 16.
- **The quorum showed no benefit**: 0.029 worse than one voice (-0.105 to 0.047).
- **The archive is not free of the problem of change.** It loses 0.12 between the still and
  the turning world, because it too must find the new meaning by trial. It still beats the
  best docket arm by 0.089 (0.028 to 0.149).
- **The implementation does find the toy's effect in the toy's world.** With one symbolic
  body, no seasons and no deviants (`probes.py`, six tuning seeds), disputed cases beat
  random ones: 0.795 against 0.471 with 3 cases, 0.846 against 0.666 with 4. So the failure
  is about the target world, not a broken mechanism.
- **A likely cause.** Asking where a reading and the carriers disagree also finds the places
  where the carriers are wrong. On four tuning seeds 10.9% of the disputed cases entered the
  law with a wrong ruling, against 5.0% of random ones (6.6% against 4.1% in a still world).
  This fits the result but was not tested as its cause.

## What this does not show

- It does not show that dockets are useless where code cannot be written down at all. The
  archive here can be filed because symbolic villagers exist. In a village without any
  writable code the rival would be `fossil`, and disputed cases did not beat that either.
- The neural villagers are a favourable case: their dreams are drawn from the same family of
  short programs as the village's words, as is the order of the symbolic search.
- Only six cases per word were tried in the target world. With 3 or 4 the choice of case may
  matter more, as it does in the toy's world.
- Tuning used six seeds per setting, with standard errors of 0.02 to 0.11, so the chosen
  settings are not sharply determined.
- `one_voice` keeps the same voice for a word within a generation, unless its carriers
  change, instead of drawing one per call. The quorum is also drawn once.
- Founders know everything. Nothing here invents a library, and splitting, merging and
  coining words, the learned jurist and neural deviants were not built.
- Choosing good teachers, a baseline the design still wanted, was not run.

## Closest prior work

From the inventor's notes, which rest on abstracts, not full papers: oracle-guided synthesis
with distinguishing inputs (Jha and others, 2010) is the core trick; teaching dimension (Jha
and Seshia); DreamCoder and Stitch, which store and compress code; iterated learning with a
bottleneck; social learning as program induction; FedMD, where different networks share
outputs instead of weights.

## Reproduce

    python -m kronos_lab full case_law
    python -m kronos_lab.experiments.case_law.tune
    python -m kronos_lab.experiments.case_law.probes
