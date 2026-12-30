# The Known Lie

Question: can a group tell evidence from its own echo?

## Idea

A village that watches its own behaviour hears itself. When everybody believes
something, that may be the world, or it may be the village repeating itself, and
watching longer does not help: a gullible village in a fickle world and a sceptical
village in a sticky world can produce exactly the same signal.

Bodies act with some noise anyway. If the village draws that noise from a shared
calendar (the drum), everyone knows which part of yesterday's behaviour was a lie.
How much of the lie is still there today measures the echo, and nothing else.

## What was built

**World** (`world.py`). A hidden herd x moves with unit variance and
autocorrelation `stick`. The village's visible behaviour F follows

    F(t) = gain*F(t-1) + 0.8*(pull*x(t) + noise) + behavioural noise + 0.2*mean(beliefs)

Four learners see yesterday's F, a weak private hint of x, and what their culture
tells them. Sixteen elders echo with the unknown `gain`. Energy is the log score of
the visible bet, noise included, against the uninformed bet N(0, 1), in nats per
tick. A season lasts 96 ticks. There are two worlds:

- `twin`: 200 possible seasons in 100 pairs. Each pair has the same spectrum with
  gain and stickiness swapped. A test checks this.
- `natural`: 324 possible seasons with unrelated gain and stickiness, with the
  ranges of the inventor's first world. Not built to need the idea.

**Mechanism** (`mechanism.py`). A recurrent belief (GRU, 16 units, shared weights)
hears the field, the hint and the drum. The synchrony r of the drum, one number per
eight ticks, starts at one half and is learned from energy together with the
weights, by gradient through the closed loop. Total noise is the same at every r,
so the drum costs nothing and gains nothing by itself. A test checks this.

**Two tiers of arms** (`controls.py`).

- *Learned*: `choir` (shared code, right key), `none` (private noise), `deaf`
  (shared code, wrong key). Can a village learn to use a drum, and keep it only if
  it works?
- *Exact*: a Bayes filter that knows how seasons are made, one Kalman filter for
  each possible season. A test compares it with textbook Gaussian conditioning. It
  shows what a drum is worth to a mind that wastes nothing, so a result cannot be
  blamed on training. It runs with no drum, the drum, a wrong key, only its own
  noise known (`solo`), all or a quarter of the noise silenced (`quiet`), outcomes
  told 1% or 10% of the time, and the true gain told (`oracle`). `readout` judges
  the village only by the returning lie. `private_only` ignores the village.

### Changes from the inventor's design

- Seasons come from a finite table instead of a continuous range, so that an exact
  filter exists.
- 4 learners and 16 GRU units instead of 8 and 40, to fit the CPU budget.
- Training uses a hand-written gradient for the closed loop. A test checks it
  against autograd.
- The larger drumless GRU (kill condition 4) is replaced in the claims by the exact
  drumless filter, which is a stronger opponent than any network of any size. The
  larger GRU was run on tuning seeds only, see below.
- `solo`, `oracle`, `quiet` and the outcome arms are exact, not learned. They are
  compared only with exact arms.

### Not built

Beliefs with more than one dimension and an echo matrix, local graphs instead of
one shared field, a quorum that decides when to drum, steering the village to a
chosen gain (it failed in the inventor's own trial), selection instead of gradient.

## Tuning

Seeds 0 to 7 for training and test. Every learned arm got the same three learning
rates and the same budget (500 steps of 48 villages). Mean growth in nats per tick:

| rate | choir | none | deaf | r of choir | r of deaf |
|---|---|---|---|---|---|
| 0.016 | 0.0364 | 0.0121 | 0.0125 | 0.775 | 0.011 |
| 0.032 | **0.0403** | 0.0144 | 0.0145 | 0.807 | 0.004 |
| 0.064 | 0.0387 | **0.0149** | **0.0150** | 0.692 | 0.002 |

Each arm uses its own best rate. Exact arms have nothing to tune. The raw log is
`tuning.json`.

The budget itself was chosen before this table, on seeds 0 to 7 and 100 to 107,
mostly by looking at `choir` and `none`. With 16 or 24 villages per step both
stayed far below their exact filters (`choir` 0.010 to 0.017, `none` 0.001 to
0.007), and r stayed near one half. A version that also fed products of the signals
to the network was tried at 16 villages, did not help, and was removed. `deaf` was
not part of that search.

**A larger drumless GRU** (kill condition 4 as the inventor wrote it): 4.1 times the
weights and 4 times the training, seeds 0 to 7, run after the full run and at one
learning rate (0.032). It reached 0.0195, against 0.0149 for `none` and 0.0403 for
`choir` on the same seeds, so it closed 18% of the choir's advantage. The kill
condition was 80%. It is supporting evidence, not part of the verdict.

## Claims, fixed before the full run

Thresholds follow the inventor's kill test. Where it asks for an interval that
excludes zero, the threshold is 0.

| Claim | Kill condition it stands for |
|---|---|
| twin world has room: exact oracle minus none at least 0.03 | 1 |
| natural world has room: the same in a world not built for the idea | 1 |
| the drum beats private noise; a working key beats a wrong key | 2 |
| the drum closes a fifth of the exact gap between oracle and none | 2 |
| r at least 0.5 with a working key, at most 0.2 with a wrong key | 3 |
| no drumless mind replaces it: the exact drumless filter closes less than 80% of the choir's advantage | 4, with a stronger opponent |
| the drum beats outcomes told 1% of the time | 5 |
| one body alone cannot do it | the inventor's `solo` arm |
| the drum beats silencing the same noise | the control the inventor named and did not run |

**What was expected when these were frozen.** Exact arms on tuning seeds 992 to 999
already pointed to two failures: the natural world has a gap of about 0.014, not
0.03, and silencing the noise gives 0.175 against 0.052 for the drum. Both claims
stay, because the first is the inventor's own first kill condition and the second is
the strongest simple use of the same power: whoever can replace noise by a code can
also replace it by nothing.

## Result: killed

One full run, seeds 1000 to 1015, 776 CPU seconds. Nine claims were supported and
two were refuted. No bug has been found since, and nothing was rerun.

| Claim | Gain | 95% interval | Needed | Status |
|---|---|---|---|---|
| twin world has room | 0.0865 | 0.0843 to 0.0887 | 0.03 | supported |
| **natural world has room** | 0.0141 | 0.0128 to 0.0153 | 0.03 | **refuted** |
| the drum beats private noise | 0.0254 | 0.0223 to 0.0285 | 0 | supported |
| a working key beats a wrong key | 0.0254 | 0.0223 to 0.0285 | 0 | supported |
| the drum closes a fifth of the gap (margin) | 0.0079 | 0.0049 to 0.0110 | 0 | supported |
| the ritual is kept when it works (r) | 0.796 | 0.744 to 0.848 | at least 0.5 | supported |
| the ritual dies when it does not (r) | 0.0014 | 0.0012 to 0.0017 | at most 0.2 | supported |
| no drumless mind replaces it (margin) | 0.0127 | 0.0101 to 0.0152 | 0 | supported |
| it beats outcomes told 1% of the time | 0.0219 | 0.0194 to 0.0244 | 0 | supported |
| one body alone cannot do it | 0.0379 | 0.0354 to 0.0404 | 0 | supported |
| **it beats silencing the noise** | -0.1207 | -0.1245 to -0.1168 | 0 | **refuted** |

Growth in nats per tick:

| Arm | Growth | | Arm | Growth |
|---|---|---|---|---|
| choir (learned) | 0.041 | | exact, drum | 0.061 |
| none (learned) | 0.016 | | exact, no drum | 0.023 |
| deaf (learned) | 0.016 | | exact, own noise only | 0.024 |
| readout only | 0.027 | | exact, a quarter silenced | 0.058 |
| private hint only | -0.095 | | exact, all silenced | 0.182 |
| natural, no drum | -0.044 | | exact, outcomes 1% | 0.040 |
| natural, drum | -0.038 | | exact, outcomes 10% | 0.094 |
| natural, gain told | -0.030 | | exact, gain told | 0.110 |

### What held

The mechanism does what it says. Synchronised noise lets a village separate the
twins. One body alone cannot do it, and an exact mind without a drum does it only
weakly. Learning alone kept the drum when the key worked (r at least 0.64 in every
seed) and dropped it when the key was wrong (r at most 0.003 in every seed). The
trained village closed 29% of the gap to knowing the gain, an exact mind 44%.

### What killed it

1. **A world that was not built for it hardly needs it.** With unrelated gain and
   stickiness, even knowing the gain exactly is worth 0.014. The drum still helps
   there in all 16 seeds, but by 0.006.
2. **Silence is a better use of the same power.** Whoever can replace private noise
   by a code can replace it by nothing. That gains 0.159, the drum 0.038. Silencing
   a quarter of the noise is already worth almost as much as drumming with all of
   it (0.003 less).
3. **Nobody wants to carry the drum.** Not a claim, but measured: the calendar is
   known, so a single body can leave the lie out of its own bet and still listen.
   It gains 0.130 over its village in the learned arm. The drum is learned here only
   because the gradient belongs to the group.

The second and third points fall if behaviour must vary for some other reason, such
as exploration, and variation from a shared code serves that purpose as well as
private variation. Then silence is not allowed and the drum is free. This experiment
has no such need in its world, so it cannot say whether that holds anywhere.

## What it does not show

- The gains in the twin world come from a world made of pairs that are hard to tell
  apart. They say nothing about how common such worlds are.
- `natural` is one choice of ranges, the inventor's. A world with more extreme gains
  could have more room.
- Every arm still loses energy in gullible seasons (choir -0.124, none -0.141). The
  drum tells a village that it is gullible. It does not cure it.
- The claim about outcomes compares exact minds. The *trained* choir only ties with
  an exact mind that is told 1% of outcomes (0.0015, interval -0.0020 to 0.0050),
  and 10% of outcomes beats even the exact drum.
- The exact filter is told how seasons are made and takes its own belief for that of
  its peers. The first favours it. The second makes it slightly less than perfect.
- `quiet` also silences the elders, as `choir` also makes them drum.
- One shared field and one-dimensional beliefs only.

## Closest prior work

As listed by the inventor, mostly from search summaries, and not checked again here.

- Probe noise in hearing-aid feedback cancellation (Guo, PhD thesis): the same trick
  in engineering, a known signal that gives an unbiased estimate of a closed loop.
- Paul et al. 2026, online control of opinion dynamics: estimates susceptibility in
  order to steer opinions, not so that members can discount their own consensus.
- Beliaev et al. 2020, synchronised exploration: shared exploration noise, used to
  reach correlated equilibria.
- Shalizi and Thomas, homophily and contagion: the same confusion in social networks.
- Bergstrom and Lachmann, the fitness value of information: source of the energy
  score.

## Independent review

Done by an agent that did not build the experiment. **The verdict stands: killed.**
One of the two reasons given for it is weaker than it looks. Raw numbers are in
`kronos_lab/experiments/known_lie/review.json`; run them again with
`python -m kronos_lab.experiments.known_lie.review_run policies|ranges|turn`.

**Frozen first?** Yes. `claims.json` was committed at 13:37 (832c14c), the result at
14:27 (83c81ba), and the claims have one commit in their history. That second commit
also made three tests smaller. The builder had already seen both refutations coming
on seeds 992 to 999 and says so above.

**Reproduction.** `run()` on 16 fresh seeds, 5000 to 5015. Two arms on seeds 1000 to
1007 also match `result.json` to the last bit.

| Claim | Original | Fresh seeds | Status on fresh seeds |
|---|---|---|---|
| twin world has room | 0.0865 | 0.0848 (0.0823 to 0.0873) | supported |
| natural world has room | 0.0141 | 0.0143 (0.0132 to 0.0154) | refuted |
| the drum beats private noise | 0.0254 | 0.0217 (0.0170 to 0.0263) | supported |
| a working key beats a wrong key | 0.0254 | 0.0214 (0.0167 to 0.0262) | supported |
| the drum closes a fifth of the gap | 0.0079 | 0.0043 (-0.0005 to 0.0091) | **undecided** |
| r with a working key | 0.796 | 0.759 (0.680 to 0.837) | supported |
| r with a wrong key | 0.0014 | 0.0014 | supported |
| no drumless mind replaces it | 0.0127 | 0.0094 (0.0053 to 0.0134) | supported |
| it beats outcomes told 1% | 0.0219 | 0.0197 (0.0160 to 0.0233) | supported |
| one body alone cannot do it | 0.0379 | 0.0353 (0.0320 to 0.0387) | supported |
| it beats silencing the noise | -0.1207 | -0.1223 (-0.1264 to -0.1182) | refuted |

Training is less reliable than the first run suggested. In 2 of the 16 seeds the
drum was hardly learned (r 0.37 and 0.57, gain 0.001 and 0.005). Over all 32 seeds
the fifth of the gap is still supported (0.0061, 0.0034 to 0.0089).

**Silence wins on the noise bill, not on knowledge.** Behavioural noise also spoils a
body's own bet, and `quiet` does not pay for that. When the silent village keeps its
clean field but every body pays for the usual noise in its own bet, it reaches 0.0238.
That is 0.0009 above no drum at all, and the exact drum beats it by 0.0346 (0.0313 to
0.0380). So the refuted claim is true as energy accounting, but it says nothing about
telling evidence from echo: silence teaches a village almost nothing, the drum does.
This comparison was made after the result and does not change the verdict.

**A stronger drumless control.** The exact filter bets its honest belief and ignores
that the bet feeds the echo, so it is not an upper bound, as its docstring said
(corrected). `TactfulBank` may hold its bet back when it suspects a gullible village,
and may pay for a public probe from its own energy. Drum and no drum each got the same
26 policies on seeds 0 to 7. An earlier random search of 45 policies agreed. In both
cases the original policy was best, so the drum's exact advantage stays 0.0356 (0.0322
to 0.0389). The smallest probe tried cost more than it taught.

**Who has to drum?** All sixteen elders obey the learners' calendar in this world. If
only the learners drum, the exact gain falls from 0.0356 to 0.0031 (0.0013 to 0.0048).
Nine tenths of the effect is the obedience of the bodies that do not learn.

**Is the natural world unlucky?** Eight seeds, exact arms, eleven versions: learners
weighing 50% or 80%, louder and quieter bodies, no hint or a strong one, weak or
strong herds, extreme gains only. Knowing the gain is worth 0.007 to 0.021 in all of
them and the interval is below 0.03 every time. This refutation is solid. The drum's
own gain is 0.002 to 0.011, and 0.023 where learners weigh 80%. There it exceeds the
value of knowing the gain, probably because it also makes the learners' own noise
known (not tested).

**A world the author did not consider: gullibility changes.** At half time half the
villages turn into their twin, and nobody announces it. The networks were trained again
in that world with the same budget and rates, on seeds 5000 to 5007.

| Comparison | Gain |
|---|---|
| choir minus none, learned | 0.0117 (0.0080 to 0.0153) |
| choir minus deaf, learned | 0.0118 (0.0083 to 0.0152) |
| choir minus none, exact | 0.0251 (0.0193 to 0.0308) |
| choir, learned, minus the exact drumless filter | -0.0009 (-0.0056 to 0.0039) |

The effect remains at about half its size, but the trained drum no longer beats an exact
mind without one. The learned calendar is the best evidence in this experiment that the
drum is used to measure: r, averaged over seeds, falls from 0.97 to 0.16 before half time and jumps back to
0.83 in the first eight ticks after the possible turn. With a wrong key it stays at
zero throughout.

**No bug explains the negative verdict.** The filter, the twins, the gradient and the
information sets were read and their tests run. Time-varying seasons were added to
`world.live` and the hand-written gradient; seasons without a turn give identical
numbers. `none` and `deaf` were best at the highest rate tried (0.064), so they may be
slightly undertrained. The size claim uses the exact filter and does not depend on it.

**Closest published work.** Titles and abstracts were checked, not full texts.

- Delarue and Vasileiadis, *Exploration noise for learning linear-quadratic mean field
  games* (https://arxiv.org/abs/2107.00839): noise common to a whole population as its
  exploration noise. There it makes learning converge; here it measures an echo.
- Shusina and Rafaely 2006 and Guo's thesis 2013, on hearing aids: a known probe gives
  an unbiased estimate of a feedback path in a closed loop. The same estimator.
- Paul et al. 2026, *On Online Control of Opinion Dynamics*
  (https://arxiv.org/abs/2603.17155): an outside planner estimates susceptibility in
  order to steer.
- Beliaev et al. 2020, *Emergent Correlated Equilibrium through Synchronized
  Exploration*: synchronised random actions, used for coordination.

What seems new is narrow: the members themselves turn noise they already have into the
probe, use it to discount their own consensus, and learn from energy alone when to do
so. That no earlier work was found is weak evidence, because the search was short.
