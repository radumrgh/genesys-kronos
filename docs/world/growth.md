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

---

## Independent review

By someone who did not build it. Plan and controllers were committed before the first run (2fe98da), two predictions before seeds
13012-13023 (e976d0a). Every number is recomputed by `growth/review_judge.py` from `final.jsonl` and `review.jsonl`.
95% intervals; seeds 13000-13011 (12) unless stated.

**Verdict: sound, if two rules about measuring are added. Adopt it as a second setting of the core, not in place of the first.**

### In plain words

The numbers above are right and hold on new seeds. Food matters now, and it is knowledge that brings people, not the other way round.
But one valley in three is so poor that hardly anybody can live there, and in those the score means little: people
who just eat raw roots can score as high as the oracle. Leave those valleys out and the rule that failed passes, the limit
on simple methods holds firmly, and most of the extra noise goes. One warning: people who copy and never try anything
themselves have three times as many children as their neighbours, yet a village made only of them does badly.

### What was checked

**The recorded numbers.** All headline figures come out the same from the raw rows with separate code. Eight runs, one for each of eight arms, repeat
exactly. Rules, frozen hashes and the prototype are unchanged; 33 tests pass.

**Fresh seeds, all valleys** (24 seeds, 13000-13023; `net2` and `told_pooled` 12):

| | Author | Review |
|---|---|---|
| G1 | 0.068 [0.031, 0.105] | 0.081 [0.036, 0.125] |
| G2 | +0.242 [0.173, 0.311] | +0.278 [0.184, 0.372] |
| G3 | +0.343 [0.264, 0.422] | +0.243 [0.165, 0.321] |
| G4, net ensemble | 0.793 [0.644, 0.942] | 0.701 [0.608, 0.794] |
| `told_pooled` | 0.999 [0.934, 1.063] | 0.965 [0.936, 0.995] |
| F1 hunger; waste | 22%; 0% | 25%; 0% |
| F2b | 1.51 [1.42, 1.60] | 1.53 [1.44, 1.63] |
| F3, children among newcomers | 0.815 [0.684, 0.946] **fail** | 0.797 [0.645, 0.949] **fail** |
| F4, swing against half the gap | 30.0 / 41.5 | 24.4 / 45.1 |

**A trivial controller does well in poor valleys.** `raw` digs where roots are biggest and eats them as they are. It scores 0.225
[0.079, 0.370] on 24 seeds, nearly three times the fixed rule, and 1.07 and 1.10 in valleys 13006 and 13021. It has almost no children: migrants
keep about 40 such people alive. The score fails there because the oracle, crowding one pit, makes hardly more than they do.
G1 still passes on the mean. The old world has the same weakness, smaller in size: `raw` 0.198 [0.072, 0.324].

**Poor valleys explain F3, most of the noise and the worry about G4.** The oracle's food differs 20-fold between valleys. In 16 of 48 it is below 1.5
per tick, in the other 32 above 2.1, with nothing in between.

| | 32 valleys where the oracle makes 2 or more | 16 poor valleys |
|---|---|---|
| F3, children among newcomers | 0.982 [0.962, 1.003] | 0.453 [0.253, 0.653] |
| G1; G2; G3 | 0.071; +0.193 [0.159, 0.226]; +0.332 [0.283, 0.380] | |
| G4, net ensemble (15) | 0.704 [0.654, 0.753], firm | |
| `raw` (16) | 0.027 [0.013, 0.042] | up to 1.10 |
| Room above the ensemble (15) | 0.251 [0.211, 0.290] | |
| SD of watching - alone; alone - rule | 0.135; 0.094 (all valleys: 0.191; 0.195) | |

The limit of 2 was chosen after seeing 36 of these valleys. It was then predicted for 13012-13023: in the 8 that count, F3
is 1.000, `raw` 0.025, G2 +0.226 [0.099, 0.354], G3 +0.287 [0.184, 0.389], as predicted. So the honest status of F3 is: failed as
written, passed under a rule about valleys that was confirmed on 8 new ones.

**Better manners on the land.** `tidy_X` is X that digs at rested pits first and knows nothing more. It adds 0.012 to the rule,
0.011 alone, 0.022 [-0.089, 0.134] (6 seeds) to the ensemble, and 0.066 [0.002, 0.130] to watching. The last is above
the 0.05 I had set, so in all valleys together the score pays a little for manners. In valleys that count it is 0.003 [-0.027, 0.034] (8).

**Can the score be gamed?** Breeding cannot be steered: whoever has 2 energy gets a child when a place is free. Hoarding stops at
3 energy. Resting when fed (`idlers`, one place in eight) leaves 0.02 times the children of the others.

**Numbers without knowledge.** With migrants for 200 places instead of 50, random reaches 0.163 [0.026, 0.300] with 84
people and the rule 0.261 [0.100, 0.421] with 103, below half of watching (0.631), as required, but not by much. Migrants must stay at 50.

**Knowledge without numbers.** Villages held at 100 people: watching still adds 0.294 [0.136, 0.452]. Learning alone adds only
0.092 [0.020, 0.164], under the line of 0.15. So G3 is knowledge; about two thirds of G2 (0.265 with room to grow) appears only when knowledge can turn into people. That is what the
design is for, but a gain in this score must not be read as a gain in what a person knows. Report food per pot next to it.

**Trying things out does not pay the one who tries.** Copycats watch like everybody else but never vary a recipe. One in eight in a
watching village, they have 3.10 [2.54, 3.77] times the children of the others (old world 1.22 [0.97, 1.54]). A village of nothing but
copycats scores 0.283 [0.116, 0.451] against 0.631. So knowing pays and finding out does not. Any experiment in which
habits are inherited will breed copycats. That is a trap if forgotten.

*Tried later, on six tuning valleys:* with an inherited habit the explorers did fall to about 1% of the people. Food was not clearly lower
(0.81 [0.47, 1.40] of the normal village), and the valley that collapsed did so in three of four runs. The bad score above is mostly that of
a village that never got started. Pits close here, but good recipes do not go stale, because new pits are drawn like the old ones. So this
world cannot test knowledge that goes out of date, and one run per valley is too few for a story about a single valley.

The village of copycats was added after the first result, not planned.

**The imitator was too weak.** Eighteen settings on seeds 100-103 did not help it on fresh seeds (0.151 [0.072, 0.231]). One recipe *per pit* instead of one in
all (`slots`) does: 0.332 [0.256, 0.409], twice as much and level with a lone learner. It replaces the old one as the crude rival.

**Constants moved by 30%** (`feeds`, `recover`, `stock`, places, founders; both ways; 6 seeds, 13000-13005). Nothing breaks. G1 0.062-0.092,
G3 0.334-0.430, F2b 1.35-1.51, waste under 0.2%, F4 passes. G2 is 0.138-0.169; these six seeds give 0.150 unmoved, so it sits on
its line there whatever the constants. The ensemble gives 0.663-0.751 with `feeds` and `stock` moved (4 seeds, wide intervals). 350 or 650
places change nothing, so 500 is not a hidden limit.

**One attempt to repair F3.** Bodies burn a quarter less, land and pits are a quarter smaller. On tuning seeds it passed everything
(F3 0.904). On fresh seeds F3 is 0.787 [0.572, 1.001], against 0.765 for the frozen design on the same valleys. Dropped. The author is right
that no rule about crowding cures a valley that cannot feed a lone learner; choosing valleys does.

### What the core should take

1. The frozen physics, as one named setting: 500 places, 50 founders, `feeds` 6, `recover` 100, `stock` 4,500, one root per dig,
   ground shared by those who dig in the same tick, a new pit starts rested.
2. Migrants only up to 50 people. Children as before.
3. Root size visible to all, and every mind weighs a pit by it. What is learned from a pot is food per full root.
4. **New: a valley counts only if its oracle makes at least 2 food per tick.** Fix the list of valleys before any other arm runs. It costs one oracle
   run each and drops about a third.
5. **New: report the ratio of sums** (food above random over all valleys, divided by the oracle's) next to the mean of ratios. It is
   hardly moved by poor valleys: over all 48, rule 0.077, alone 0.278, watching 0.589, and 0.707 [0.669, 0.755] for the ensemble (24).
6. Rivals to add: `raw`, `slots`. Report next to the score: people, share of children among newcomers, food per pot.
7. The old setting stays the default for questions about knowledge. It costs about a third of the time and is still a little quieter.

Do not take over F1 as evidence: with room to grow, nothing is ever wasted. Do not say that hunger is the main cause of death (18% in
valleys that count). F2b and the short lives of those who cannot watch are the evidence that food matters.

### Not done, and doubts

- The ensemble was not retuned for this world, only given better manners, and that on 6 seeds. The shared net was not rerun.
- 48 valleys, but only 8 test the rule about poor valleys as a prediction, and none of those 8 had the nets.
- Cut for time: `tidy_net2` on 13006-13011, and the ensemble in the attempted repair. `recover`, places and founders were moved without the ensemble.
- Tablets, G5, the opening score and runs of 20,000 ticks are still unmeasured here.
- Times were taken on a shared machine: ensemble 17.2 CPU seconds per 1,000 ticks on the mean, 26.2 at worst.

Files: `growth/review_attack.py` (plan and controllers), `growth/review_judge.py`, `growth/review.jsonl` (1,058 runs).
