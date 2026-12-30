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
