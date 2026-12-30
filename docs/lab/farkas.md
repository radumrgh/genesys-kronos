# Farkas Minds

Question: can minds with different brains convict a set of lies, and act better for it?

Code: `kronos_lab/experiments/farkas/`. Tests: `tests/lab/test_farkas.py`.

## The idea

A sentence is a constraint on what the listener's function may be:
`|sum_j a_j f(x_j) - b| <= eps`, signed by its author. No weights are sent. Each
listener compiles the sentence into its own random features and projects its weights
onto what the sentence allows. The weights are therefore a ledger of sentences and
multipliers. The dual objective of that projection, called tension, can never pass
`R^2 / 2` while a mind of size `R` satisfies everything heard. Above it, the
multipliers prove that the sentences cannot all be true, and a short quote lets other
brains derive the contradiction again.

## What was built

| Part | Where | Notes |
|---|---|---|
| Sentences, ledger, hearing by projection | `mechanism.py` | Hildreth's dual coordinate ascent, with an exact step on the working sentences every 8 sweeps (same optimum, about 4 times faster) |
| Tension, bound, trial | `FarkasMind` | A trial opens above the bound and closes below it |
| Shrunk quote, re-derivation in other bodies | `shrink_proof`, `rederives` | The receiver never sees the accuser's multipliers |
| Conviction | `Juror` | Only one's own measurement convicts; the author's whole ledger share is deleted and the mind recompiles |
| Village | `world.py`, `live` | 12 villagers, 4 can taste around 2 home regions, 8 can only compare along one route; every sentence reaches 60% of the village; 40 days of choosing 1 of 5 sites; eating teaches; every check costs energy |

Changes from the inventor's toy, each making the test harder or fairer:

- **Survival and learning from meals.** A meal is a sentence by oneself, so the solo
  learner improves over its life. The toy scored beliefs only.
- **Partial hearing.** In the toy everybody heard everything, so every mind could derive
  every proof alone and a quote carried no news.
- **R is not given.** The toy told agents 1.15 times the true size. Here the size varies
  between worlds (2 to 4) and R is inherited: 1.05 times the largest size that sixty
  honest tuning villages ever needed. `told_radius` keeps the inventor's version.
- **Different metric for caught liars.** Some liars never talk about the place the ring
  lies about, so all their sentences are true. Only liars with a false sentence count.

Controls that the inventor named or implied and never ran:

- `robust`: speaker-reweighted ridge regression with a calibrated alarm, given the same
  trials, checks, quotes, meals and information (K5).
- `adaptive3`, `adaptive5`: a ring that sees all honest speech, knows the bound, wants the
  village to avoid its richest region, and rehearses the largest coherent lie that raises
  no proof (K7). `evasive5` does the same against the alarm of `robust`.
- `drift` (the world changes on day 20 and nobody lies) and `overconfident` (two honest
  speakers with three times the error they state).
- `nearest`: the controller of a few lines.

Left out, because the central claim does not depend on them: the learned proposer and
derived sentences (mechanism part 6), the learned body and inheritance by newborns
(part 7), one-sided sentences, eviction from a full ledger. The learned body also has an
open problem: training the features changes the size of the mind that holds the truth, so
the bound would need recalibrating each time.

## Claims, fixed before the full run

| Claim | Inventor's test | Threshold | Why this number |
|---|---|---|---|
| speech halves the regret of solo, value-only, predictions | K1 | log2 regret lower by 1 | "must at least halve" |
| speech halves the regret of averaging weights across private bodies | K2 | 1 | same; `fedavg` in one shared body is reported, since the inventor already conceded it |
| no false proofs | K3 | at most 1% of honest villages | inventor's number; 13 villages per seed |
| proofs travel | K4 | at least 80% of other brains accept | inventor's number |
| proofs beat believing everybody | K5 | regret lower by 0.02 | the inventor gave no number. A tie has to count as a failure, so zero will not do; 0.02 is 2% of the gap between random and best choice |
| proofs beat robust regression | K5 | regret lower by 0.02 | same |
| honest talk shrinks the largest quiet lie | K7 | halved from 3 to 50 sentences per villager | "must do less damage"; halving is stricter than any decrease. The toy, with one liar, saw a factor of 3.5 |

K6 (multipliers should choose what to check) had already failed in the toy, so it is an
ablation here and not a claim. All regrets run from 0 (best site on offer) to 1 (random).

## Tuning record

`python -m kronos_lab.experiments.farkas.tune`. Alarm thresholds, for proofs and for the
statistical control alike: 1.05 times the highest reading in 60 full honest lives (seeds
100 to 159). Selection: mean regret on seeds 200 to 211, `ring3` and `ring5` for the two
arms that hold trials, the honest village for the rest. Six configurations per arm. A
second round of four went to `farkas` (when and how to quote, chosen by acceptance) and,
to keep the budgets equal, to `robust`.

| Arm | Tried (regret) | Chosen |
|---|---|---|
| farkas | R inherited 4.517: check by residual 0.0469, by residual inside the proof 0.0472, by multiplier 0.0410; R scaled from own experience: 0.1698, 0.1694, 0.1603 | inherited, multiplier |
| farkas, quoting | tension 1.5x / margin 1.3: 82% accepted; 1.5x / 1.6: 92%; 2.9x / 1.3: 85%; 2.9x / 1.6: 95% (regret 0.0410, 0.0446, 0.0417, 0.0440) | 2.9x, 1.6 |
| robust | ridge 0.02 with scale 0.05, 0.1, 0.3: 0.0205, 0.0240, 0.0264; ridge 0.1: 0.0211, 0.0258, 0.0270; second round: 0.005/0.02 0.0312, 0.005/0.05 0.0303, 0.02/0.02 0.0192, 0.1/0.02 0.0187 | ridge 0.1, scale 0.02, alarm 0.085 |
| solo | projection 0.1072; ridge 0.005 to 0.3: 0.0872, 0.0886, 0.0953, 0.1007, 0.1168 | ridge 0.005 |
| value_only | projection 0.0602; ridge: 0.0385, 0.0413, 0.0482, 0.0526, 0.0697 | ridge 0.005 |
| predictions | projection 0.2974; ridge: 0.2484, 0.1829, 0.1494, 0.1346, 0.1116 | ridge 0.3 |
| nearest | 1, 2, 3, 4, 6, 9 neighbours: 0.2856, 0.2647, 0.2572, 0.2567, 0.2690, 0.2874 | 4 |
| weight_average | share 0 to 1: 0.1134, 0.1147, 0.1170, 0.1172, 0.1199, 0.1538 | share 0, so averaging private bases never helped |
| fedavg | 10, 30, 60 rounds: 0.0214, 0.0108, 0.0079; 20 local sweeps instead of 5 change nothing | 60 rounds, 5 sweeps |

`oracle` and `proof_then_ridge` use the inventor's ridge of 0.02, untuned. Ablations
inherit the settings of `farkas`.

Learning R from one's own experience failed: the ratio between what the village needs and
what one's own senses needed has a median of 1.4 and a maximum of 14.9, so a bound that
never convicts honest villages never convicts anybody.

Two defects of the implementation were found and repaired on tuning seeds, before
freezing. Proofs were first quoted as soon as they existed, where the design says to
let tension grow first: such unripe quotes convinced 0 to 57% of other brains. And the
exact step that speeds up hearing accepted garbage when two sentences named the same
place; a test now covers it.

The tuning runs already suggested that `robust` would win. The claim stayed as the
inventor's K5 demands.

World gate, on the tuning seeds: `nearest` lives 21 of 40 days and `solo` 33, against 40
for pooled honest speech in the shared body.
