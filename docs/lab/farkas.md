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

World gate, on the tuning seeds: `nearest` lives 21 of 40 days and `solo` 33, against 39.6
for pooled honest speech in the shared body.

## Result: killed

One full run, seeds 1000 to 1019, 805 CPU seconds, `result.json`. No bug was found after
it, and it was not repeated.

| Claim | Gain | 95% interval | Needed | Status |
|---|---|---|---|---|
| speech against solo (log2 regret) | 3.66 | 3.30 to 4.02 | 1 | supported |
| speech against value-only | 2.50 | 2.17 to 2.83 | 1 | supported |
| speech against predictions | 3.71 | 3.27 to 4.14 | 1 | supported |
| speech against averaging private weights | 4.02 | 3.62 to 4.42 | 1 | supported |
| false proofs in honest villages | 0 of 260 | | at most 1% | supported, see below |
| proofs travel | 93% | 86% to 100% | 80% | supported |
| proofs against believing everybody | 0.132 | 0.060 to 0.204 | 0.02 | supported |
| **proofs against robust regression** | **-0.011** | **-0.017 to -0.004** | 0.02 | **refuted** |
| honest talk against quiet lies (log2) | 2.92 | 2.43 to 3.41 | 1 | supported |

| Arm | Regret, honest | Regret, lies | Guilty caught | Trips | Days lived, lies |
|---|---|---|---|---|---|
| farkas | 0.0086 | 0.0280 | 68% | 31 | 37.0 |
| told_radius | 0.0086 | 0.0250 | 71% | 33 | 37.1 |
| proof_then_ridge | 0.0054 | 0.0278 | 68% | 31 | 36.8 |
| no_proof | 0.0086 | 0.1602 | | | 31.2 |
| no_quote | | 0.0300 | 66% | 28 | 36.4 |
| residual_check | | 0.0339 | 71% | 50 | 36.0 |
| random_check | | 0.0562 | 65% | 107 | 33.5 |
| **robust** | 0.0072 | **0.0173** | 64% | 22 | 37.4 |
| reweight_only | 0.0072 | 0.0351 | | | 36.2 |
| fedavg (one shared body) | 0.0096 | | | | |
| value_only | 0.0473 | | | | |
| predictions | 0.0986 | | | | |
| weight_average | 0.1221 | | | | |
| solo | 0.0941 | 0.0969 | | | 30.1 |
| nearest | 0.2829 | | | | |
| oracle | 0.0054 | 0.0090 | | | 38.1 |

Trips are totals per village.

The answer to the question is split. Yes, minds with different brains can convict a set
of lies, with a quote of about 10 sentences that 93% of other brains derive again. No,
they do not act better for it than minds that run a calibrated robust regression with
the same trials.

### What the ablations say

All differences are paired over the 20 seeds. These comparisons were not claims, and
they are not corrected for their number.

- **Speech as constraints carries the gain, not the proof.** Relational sentences cut
  regret to less than a fifth of what values alone allow.
- **The loss is not only the projection rule.** The hybrid that tries by tension and acts
  by regression does better in honest villages (-0.0032, -0.0045 to -0.0020) but not under
  lies (-0.0003, -0.0061 to 0.0056).
- **Trials matter for both.** Without them, regression loses 0.018 (0.009 to 0.027). The
  value lies in measuring and banning, whichever statistic opens the trial.
- **Broadcasting the proof was not shown to help:** without quotes regret is 0.0019 higher
  (-0.0016 to 0.0055), even though each villager misses 40% of the talk. Proofs travel,
  but little depends on their arrival.
- **Multipliers did guide inquiry here**, against the inventor's finding (K6): checking the
  largest residual cost 0.006 more regret (0.0004 to 0.011) and 19 more trips. Random
  checks cost 0.028 more.

### The controls nobody had run

- **A rehearsed ring neutralises the proofs.** Against `adaptive3` and `adaptive5` the
  mechanism does no measurable better than believing everybody (differences -0.0032 and
  +0.0015, both intervals contain zero). Robust regression does better there (by 0.009 and
  0.019), but that ring rehearsed against tension only.
- **The reverse ring does not rescue the idea.** `evasive5` rehearses against the alarm of
  `robust`, and `robust` still has half the regret of `farkas` (0.028 against 0.057).
- **A changed world looks like a lie.** Under `drift` nobody lies, yet each villager bans
  3.4 honest neighbours on average (3.3 with `robust`). Neither can tell the two apart.
- **Overconfident speakers** were almost never convicted (0.004 per villager).
- **Honest talk does shrink the lie a ring can hide,** from 0.50 to 0.07 (geometric means;
  0.53 to 0.08 with five liars of twelve). In 11 of 20 villages the dense value sits on
  the floor of 0.05 that the metric cannot go below, so the true fall is larger.

## What the result does not show

- Zero false proofs in 260 villages is compatible with a true rate of up to 1.15% at 95%
  confidence. The interval of the contract is degenerate when every seed gives zero, so
  "supported" is slightly too strong for K3.
- The guarantee is about minds in the listener's own features, not about the truth. With
  700 honest sentences, 2 of 20 villages pass the inventor's bound of 1.15 times the true
  size without any lie, because finite random features need a larger mind to say the same
  thing. Leaving those two out, the K7 gain is 2.80 (2.28 to 3.32).
- 3 of the 20 seeds gave no quote ripe enough to be judged, so "proofs travel" rests on 17.
- `ring_bound` and the alarm are known to the rings. A ring that rehearses against both
  defences at once, or that frames honest speakers, was not built.
- Villages have 12 members and 168 sentences, and the features are random, not learned.
- `oracle` is not a strict bound: it discards only false sentences but uses an untuned
  ridge, and a lucky control may beat it on one seed.

## Worth keeping

Sentences as constraints over a shared description of situations, each compiled into a
private body, with relations beside values. It beats every way of sharing beliefs that
was tried across different bodies, and matches federated averaging, which needs one body
(-0.0010, -0.0031 to 0.0012). Trials by one's own measurement are also worth keeping. As
K5 prescribes, the proof layer goes: a calibrated robust regression can open the trials.

## Closest prior work

As collected by the inventor from search summaries, not re-read here: infeasibility
certificates for attacked sensors (Imhotep-SMT, Shoukry et al. 2015); robust distributed
learning by projections (Chouvardas, Slavakis, Theodoridis 2011); randomized Kaczmarz with
adversarial workers (Huang, Li, Needell); learning from hints (Abu-Mostafa 1992);
distributed truth maintenance (Malheiro, Jennings, Oliveira).

## Independent review

Done by someone who did not build it. Code: `review.py`, tests:
`tests/lab/test_farkas_review.py`. The judged arms, `claims.json` and `result.json` are
untouched. **The verdict stands: killed.** No bug was found that explains it.

**Order of events.** `claims.json` was committed alone, 50 minutes before the result, and
has one commit. Between the two only `result.json` and this document changed. The record
depends on commit times, which the author's machine wrote.

**Reproduction.** Seed 1000 gives the stored numbers again for `farkas` and `robust`. On
12 fresh seeds (5000 to 5011) all nine claims get the same status:

| Claim | Gain | 95% interval | Status |
|---|---|---|---|
| speech against solo | 3.42 | 2.95 to 3.88 | supported |
| against value-only | 2.37 | 1.84 to 2.91 | supported |
| against predictions | 3.57 | 3.17 to 3.98 | supported |
| against averaging weights | 3.84 | 3.41 to 4.28 | supported |
| false proofs | 0 of 156 | | supported |
| proofs travel | 92% | 83% to 101% | supported |
| proofs against belief | 0.207 | 0.123 to 0.291 | supported |
| **proofs against robust regression** | **-0.020** | **-0.030 to -0.009** | **refuted** |
| honest talk against quiet lies | 3.41 | 3.03 to 3.80 | supported |

**Stronger controls.** Tuned on the author's seeds and rules, and committed before any
fresh seed was run with them. 20 fresh seeds (5000 to 5019):

| Arm | Regret, honest | Regret, lies | Guilty caught | Trips |
|---|---|---|---|---|
| farkas | 0.0088 | 0.0458 | 72% | 34 |
| robust | 0.0072 | 0.0163 | 73% | 25 |
| proof_then_robust | 0.0072 | 0.0185 | 73% | 35 |
| **evidence** | **0.0054** | **0.0086** | **81%** | **27** |
| no_proof | 0.0088 | 0.2506 | | |
| calibrated_predictions | 0.0351 | | | |

- `evidence` is a Gaussian process that asks whether some speakers describe another
  world (their own smooth error added to the truth), and opens a trial on the Bayes
  factor. It had ten configurations, as `farkas` did: ridge 0.005, 0.02, 0.1; lie size 1
  or 5; lies independent or shared. Tuning regrets ran from 0.0074 to 0.0236; chosen 0.02,
  1, independent, alarm 4.884. `farkas` has 0.037 more regret (0.016 to 0.058). `evidence`
  is as good as the author's oracle (0.0091 on 12 of these seeds), so little is left to
  win. Its assumption that a lie is smooth is true in this world, and it raised one false
  alarm in 20 honest villages, though it banned nobody honest.
- `proof_then_robust` tries by tension and acts by the tuned robust regression. It is
  0.027 better than `farkas` (0.013 to 0.042) and not distinguishable from `robust`
  (-0.0022, -0.0068 to 0.0025). So the loss lies in how the mind acts before a trial is
  over: projection must satisfy a liar who is not yet convicted. The author's hybrid acts
  by plain ridge, which does the same, and therefore missed this. As a way to open
  trials, tension adds nothing measurable and costs ten more trips.
- `calibrated_predictions` repairs a weak control. The author's `predictions` states a
  value everywhere with an error of 0.06, even about places the speaker knows nothing of.
  With honest uncertainty, tuning regret falls from 0.112 to 0.031 (ridge 0.005, six tried).
  Speech as constraints still wins, by 1.96 in log2 (1.66 to 2.26), not by 3.7.

**Other worlds.** Same 20 seeds. "Recalibrated" sets each alarm again on 60 honest lives
of that world. Gains are of `farkas` in regret under lies; negative is worse.

| World | Alarms | farkas | robust | evidence | Gain over robust | Honest villages with a proof |
|---|---|---|---|---|---|---|
| stated errors from 0.03 to 0.6 | inherited | 0.068 | 0.036 | 0.012 | -0.032 (-0.047 to -0.017) | 0 of 20 |
| same | recalibrated | 0.066 | 0.038 | 0.012 | -0.028 (-0.043 to -0.012) | 0 of 20 |
| value has one cliff of height 1 | inherited | 0.132 | 0.079 | 0.095 | -0.053 (-0.067 to -0.039) | **20 of 20** |
| same | recalibrated | 0.257 | 0.098 | 0.103 | -0.160 (-0.201 to -0.118) | 0 of 20 |

- Honest speakers who say how sure they are should favour sentences with a tolerance. They
  do not. The negative result is therefore not an artefact of equal precision.
- One cliff that no smooth mind can hold is enough for every honest villager to "prove"
  that somebody lies (`robust` alarms everywhere too). Recalibrating gives R = 98; then
  no proof can be reached, 0.3% of the guilty are caught, and `farkas` equals believing
  everybody. "No false proofs" is a property of a world that fits the body's kernel.

**Objections to the claims.**

- K5 against `robust` could not be passed. It needs a gain of 0.02, and the whole regret
  of `robust` is 0.017 (0.019 in tuning, known before freezing). A flawless mind would
  have failed. This does not save the idea, because the measured gain is significantly
  below zero, but the threshold should have been a share of the regret left to win.
- K3 looks at 3 villagers at the end of childhood in 12 of every 13 villages. Through
  whole lives with all villagers, no proof appeared in 200 more honest villages (seeds
  6000 to 6199; `robust` alarmed in 1). That supports K3 better than the judged count, yet
  zero of 200 still allows a true rate of 1.5%.
- K2 compares with a control whose tuned share is 0, so it repeats K1 against a solo mind
  whose birth weights are fixed. It says nothing more about averaging.
- Smaller statements that did not hold on fresh seeds: the author's hybrid was better than
  `farkas` under lies (0.0099, 0.0035 to 0.0163), and checking by multiplier rather than
  residual was no longer distinguishable (0.0086, -0.0092 to 0.0264). `fedavg` was at best
  equal again (0.0018, 0.0000 to 0.0036).

**Closest published work.** The first two were checked in their text.

- Shoukry et al., [arXiv 1412.4324](https://arxiv.org/abs/1412.4324) (2014): a convex
  check finds a set of sensors inconsistent, a heuristic shortens the UNSAT certificate,
  and it names the sensors that may be attacked. This is the proof layer, for one solver
  and a linear system.
- Scharnhorst et al., [arXiv 2104.09582](https://arxiv.org/abs/2104.09582) (2021): the
  same feasible set (bounded kernel norm, bounded noise) and its dual, with the remark
  that new samples can make it infeasible and a lower estimate of the norm from data.
- Konstantinov and Lampert, [arXiv 1901.10310](https://arxiv.org/abs/1901.10310) (2019):
  weighting untrusted sources, close to `robust` (abstract read). Groot, Birlutiu and Heskes (2011,
  [doi](https://doi.org/10.1007/978-3-642-21738-8_21)): Gaussian processes with several
  unreliable annotators, close to `evidence`. Khanduri et al. (ICLR 2022): kernel learning
  without exchanging parameters. The last two were read as search summaries only.

What we did not find elsewhere: quoting a shortened certificate to a learner with other
random features, who derives it again. That part works here and earns nothing here.
