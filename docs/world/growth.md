# Food that matters: room to grow and crowded pits

## In plain words

**The fault.** In the Craft valley, people who share what they know make far more food than they can eat. About 60% of it
feeds nobody, 3% of deaths are from hunger, and a good cook has no more children than a bad one. Knowing a lot does not
help anyone to live.

**What we changed.** Two things. There is now room for more people, 500 places instead of 50. And each pit can feed only so
many diggers: up to that number roots are full size, beyond it they shrink. Everyone can see how big the roots are at each
pit, and all minds take it into account in the same way.

**What happened.** Surplus turns into people. Villages grow until food only just feeds them, and how large they
get depends on what they know:

| Village | People, old world | People, new world |
|---|---|---|
| Fixed rule | 37 | 51 |
| Everybody learns alone | 48 | 107 |
| Everybody may watch a neighbour | 49 | 190 |
| Knows everything (oracle) | 50 | 286 |

No food is thrown away any more. In a watching village the better half of the cooks now have 1.5 times as many later
children as the worse half; before it was 1.05. People who cannot watch live 370 ticks instead of their neighbours'
1,069, and leave almost no children.

**What did not work.** One of the rules we fixed beforehand fails: a village of lone learners should live by its own
children, and in 8 of 24 valleys it lives on newcomers from outside. The old world fails the same rule, in 7 of 24. Those
valleys are simply poor. Hunger is still not the main cause of death where people watch: 22%, not the third we hoped for. The
rule was "a third of deaths, *or* at most a third wasted", so it passes on waste alone. And the
limit on simple methods holds only by a hair, as it did before.

**Do booms and collapses drown the effect of knowledge?** No. Numbers do swing, by 18% of the mean in a watching village
against 1% before, and the worst village once fell to a third of its mean. But watching still means 1.8 times as many
people as learning alone. The price is noise: a study needs about 1.6 to 1.8 times as many valleys for the same precision.

**Advice.** Use this version for questions about survival, inheritance and who has children. Keep the old one
for questions about what people know: it is cheaper, quieter and its scale is better understood.

---

## 1. The design

Everything is the prototype's stage `base` except:

| | Value | |
|---|---|---|
| Places | 500, 50 founders | a village starts as before |
| `feeds` | 6 digs per tick for the valley, 1 per pit | about 50 people at full roots, the old village |
| Ground of a pit | regains 1/100 of a full ground per tick, never more than full | each root takes a hundredth of what is there; diggers of one tick dig in turn and share alike |
| Size of a root | the share of ground that is there | food to the body = size x food per full root |
| Pit stock | 4,500 roots, one per dig however small | |
| Migrants | 0.004 per tick for each place missing up to 50 | the old rule; 500 places must not bring ten times the migrants |
| What a person learns from a pot | food per full root | the size is visible, so recipes stay comparable |
| All minds | promise of a pit x size of its roots | one shared rule; no setting was changed |

With 50 places and no ground the code gives the prototype's food to the last digit for twelve kinds of mind (`test_valley.py`).

**Why it can work at all.** With a fixed number of places, whatever feeds a lone learner leaves a watcher in surplus. Here
scarcity depends on numbers. A small village of lone learners meets full roots. A village of watchers grows until its roots
are small.

## 2. The score

There are no fixed places to divide by, so the score is the food the whole valley makes per tick, ticks 4,000-10,000,
with random = 0 and the oracle = 1 in the same valley. The land is the same in every arm. People-ticks lived, on the same scale,
agree with it (last column).

**1 is not the ceiling.** The oracle does what is best for one person: it crowds the best pits and leaves the ground of poorer
ones idle. An oracle that digs first where the ground is rested makes 1.195 [1.102, 1.288]. So in poor valleys even a shared
net can beat the oracle. We found this while tuning, left the verdicts on the scale fixed at the start, and give the
stricter scale next to it.

## 3. Results

Fresh seeds 12000-12023 (the nets and `told_pooled`: 12000-12011), frozen in commit 7e82272, each run once. Means with 95% t
intervals over seeds.

| Arm | Seeds | Score | Same, steward = 1 | People-ticks |
|---|---|---|---|---|
| Fixed rule | 24 | 0.068 [0.031, 0.105] | 0.061 | 0.062 |
| One-recipe imitator | 24 | 0.150 [0.101, 0.199] | 0.135 | 0.147 |
| Alone | 24 | 0.310 [0.251, 0.369] | 0.263 | 0.300 |
| Watching | 24 | 0.653 [0.568, 0.739] | 0.548 | 0.660 |
| *Shared net* | 12 | 0.747 [0.613, 0.880] | 0.631 | 0.780 |
| *Net ensemble* | 12 | 0.793 [0.644, 0.942] | 0.668 | 0.828 |
| *Told the principles, shared memory of pits* | 12 | 0.999 [0.934, 1.063] | 0.852 | 1.032 |

| Rule (fixed before any run) | Result | Verdict |
|---|---|---|
| G1 rule at most 0.4 | 0.068 [0.031, 0.105] | pass, firm |
| G2 learning adds 0.15 | +0.242 [0.173, 0.311] | pass, firm |
| G3 others add 0.15 | +0.343 [0.264, 0.422] | pass, firm |
| G4 shared net at most 0.8 | 0.747 [0.613, 0.880] | pass on the mean only |
| G4 net ensemble at most 0.8 | 0.793 [0.644, 0.942] | pass on the mean only, by 0.007 |
| G7 at most 30 CPU seconds per 1,000 ticks | ensemble: mean 17.2, worst 27.2 | pass, little room |
| F1 a third of deaths from hunger, or at most a third wasted | hunger 22.4% [15.2, 29.7]; wasted 0.0% | pass, on waste only |
| F2a those who can watch leave 1.25 times the children | 26.8 [11.5, 62.6] times | pass, firm, but see below |
| F2b better half leaves 1.25 times the children | 1.51 [1.42, 1.60] (23 valleys) | pass, firm |
| F3 lone village: 20 people | 107 [76, 138] | pass, firm |
| F3 lone village: 90% of newcomers are children | 81.5% [68.4, 94.6] | **fail** |
| F4 swings at most half the gap between watching and alone | 30.0 [25.0, 34.9] people against 41.5; none below a quarter | pass |

The same 24 valleys in the old world:

| | Old | New |
|---|---|---|
| G2; G3 | +0.241; +0.238 | +0.242; +0.343 |
| Deaths from hunger, watching | 2.6% | 22.4% |
| Food wasted, watching | 60% | 0% |
| F2b, better half over worse half | 1.05 [0.96, 1.14] | 1.51 [1.42, 1.60] |
| F2a, can watch over cannot | 2.01 [1.51, 2.68] | 26.8 [11.5, 62.6] |
| F3, children among newcomers, alone | 87.3% [77.0, 97.6] | 81.5% [68.4, 94.6] |

## 4. How to read this

- **Low waste proves little by itself.** Only a full store wastes food, and with room for a child nobody's store fills. We
  expected that before the first run. The evidence that food binds is F2b, the size of the villages and the short lives of those who
  cannot watch.
- **The energy account says the same more strongly.** Bodies burn 93% [89, 96] of the food a watching village makes; in the old
  world 33% [25, 42]. The rest here is mostly what people still hold when they die (not measured separately).
- **F2a does not tell the two worlds apart as a pass or fail.** Its line of 1.25 is passed by the old world too. Only the size
  of the ratio changed.
- **F2b is a correlation.** Knowledge is measured before the children are counted, but a cook may be good for reasons that
  also help in other ways. F2a is the causal test: who cannot watch is decided by the place alone.
- **Can "a lone learner survives" and "a sharing village has no surplus" both hold?** In 16 of 24 valleys, yes. In the other 8 a
  lone village needs newcomers. Crowding is not the main reason, since 7 valleys fail in the old world too;
  it takes 0.058 [-0.013, 0.129] off the share of children. No crowding rule can help
  a valley where a lone learner starves at full roots. That needs richer valleys, or children who start with more.
- **G4 stays where it was.** 0.760 [0.721, 0.799] on 36 seeds in the old world, 0.793 on 12 here. Do not count on it. Judge a new
  mind by its paired gain over the ensemble. The room above it is 0.205 [0.090, 0.321] up to `told_pooled`.
- **The imitator fell from about 0.5 to 0.15.** One recipe for one pit is not enough when the good pit is crowded. This is not
  caused by the shared rule about root size: without it the imitator gets 0.028 against 0.128 (tuning seeds,
  `check_imitator.py`). But its settings were chosen for the old world, and a retuned one may do better. Until that is done, do
  not claim that imitation is worthless here.
- **More noise.** The paired difference between watching and alone has a standard deviation of 0.188 (old: 0.140), between
  alone and the rule 0.164 (old: 0.131).

## 5. What was tried first

Tuning seeds 100-107. Every step was written into `growth/RULES.md` before the next run.

| Design | Result | |
|---|---|---|
| 1. Room only, 200 places | full at once; 58% wasted, 4% of deaths from hunger | dropped |
| 2. One ground for the valley, roots shrink from the first digger on | food binds, knowing pays; but G2 0.097 and 71% of the lone village's newcomers are migrants. With twice the land G2 is 0.074 | dropped |
| 3a. Each pit feeds so many at full size; a pit loses root *size* | G2 0.202, G3 0.402, but the ensemble reaches 0.866 (4 seeds): with small roots a pit gives many more pots, and each is a lesson | changed |
| 3b. As 3a, a pit loses one *root* per dig | G2 0.204, G3 0.336, ensemble 0.803 | **frozen** |
| 3c. As 3b, pits a third smaller | G2 0.217, G3 0.368, ensemble 0.820 | not better |

Why 2 fails is worth keeping: if roots shrink from the first digger on, even twenty migrants spoil the ground for a lone
learner. Scarcity must begin only above the size of a small village.

Things that went against the plan:
- The first runs of 3a were thrown away: a crowd digging in one tick could take up to twice what grows. Repaired and tested; the
  void runs are in `void_mass_leak.jsonl`.
- 3b already failed F3 on the tuning seeds, and by my own rule should have been dropped. I went on because no design that keeps
  full roots as they are could pass, and wrote that down before the fresh seeds. The line was not moved, and it counts as failed.
- 3b also missed G4 on the tuning seeds by 0.003.

## 6. Not done, and doubts

- Nothing was retuned for the new world: not the learners, not the nets, not the imitator. A retuned rival could pass 0.8.
- Only 12 seeds for the nets. The ensemble's interval, 0.644 to 0.942, says little about the line.
- In 8 of 24 valleys the oracle fills 480 or more of the 500 places. It makes about as much there as the ground can give, so more
  places would add little; this was not tested.
- Tablets, the shared table and "told the principles without memory" were not run. G5 (a life is too short), the opening score, runs
  of 20,000 ticks and constants moved by 30% were not repeated.
- `feeds` and `recover` were each tried at one value in the final design. How much the result depends on them is unknown.
- CPU times were taken on a busy machine and are probably too high. The ensemble slows down with the number of people, so in a richer
  valley it could pass the limit of 30.

## 7. Files, in `growth/`

| | |
|---|---|
| `RULES.md`, `frozen.sha256` | reasoning, pass rules, every change in order, and what was frozen |
| `valley.py`, `minds.py`, `frozen.py` | the new valley; the prototype's minds with the shared rule; import of the frozen prototype from a private copy |
| `run.py`, `judge.py`, `swings.py` | `python run.py crowded 12000-12023 rule,alone out.jsonl`, then `python judge.py out.jsonl` |
| `test_valley.py`, `check_imitator.py` | tests; the check of the imitator |
| `final.jsonl`, `summary.txt`, `tuning.jsonl` | results on fresh and on tuning seeds |
| `void_mass_leak.jsonl`, `steward_richest_recipe.jsonl` | runs that count for nothing, kept for the record |
