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
