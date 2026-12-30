# Mortmain (dead hand)

**Question:** can a civilisation learn what no individual can live to learn?

**Verdict: killed.** Three of nine frozen claims were refuted and two are undecided. The
mechanism learns what no individual could, but so does a plain counting controller,
to within 3% of its welfare. Gossip, its form of exploration, turned out to be
decorative.

## The idea

A villager lives one life, made of 8 practices out of 20 on offer. Hidden sets of
one to three practices kill whoever does all of them. Learning a lethal set first
hand means being dead, so only the village can learn it.

The village is the network. Each of 64 houses is a hidden unit: it holds a creed
("whoever does all of these dies") and a stake of wealth on it. The training data
are the lives of the villagers, and the creeds decide which lives come next.

## The mechanism as built

- **Price.** A life `h` is priced at `p = 1 - (1 - b0) exp(-sum of the stakes whose
  creed covers h)`, with background risk `b0 = 0.03`.
- **Settlement.** Each covered life costs a house 1 if it lived and pays `(1-p)/p`
  if it died. This is exactly the derivative of the log-likelihood in the house's
  own wealth (tested against a numerical derivative). Wealth is multiplied by
  `exp(rate * cash)`. A house below 0.08 is bankrupt.
- **Birth.** A death the market did not price founds creeds. The heir starts from
  the whole life of the dead and drops every practice that no survivor on record
  proves to be needed (schism).
- **Eviction.** If there are more unforeseen deaths than empty seats, the poorest
  houses lose theirs.
- **Gossip.** Each newborn hears creeds in proportion to their wealth and avoids
  what they heard. Whoever misses a doubtful creed tests it without knowing.
- **Questions.** The Crown pays a bounty on the practices of a region that the
  village has always ignored. The answer is the price of hypothetical lives there.

Nobody had reviewed the inventor's code, so this is a rewrite. Marriage and the
merging of equal creeds were left out: the inventor measured no benefit.

### Parts that were not built before

- **Depth** (`council`): creeds whose clauses are other creeds. Taken literally it
  adds nothing, because a conjunction of conjunctions is a conjunction (tested). So
  a council fires when enough of its clauses hold, one more than any survivor on
  record had. Clauses are practices and living creeds.
- **Causes delayed past a lifetime** (`lag` world): some sets are split between a
  life and the grandparent's life, or lie wholly in the grandparent's. The village
  keeps a registry of grandparents. The planner of every arm multiplies in the
  survival of a grandchild who would live the same way.
- **Tolerance** (`tolerant`): my addition, not the inventor's. A new creed may be
  contradicted by a small share of the survivors. It is reported and decides nothing.

Not built: the run inside the village engine (kill test a, first half). The lab may
not import `village_sim`, so the comparison with neural networks is made here.

## Controls

Every arm uses the same planner and sees the same offers, luck and lives.

| arm | what it is |
|---|---|
| oracle, ignorant | true risk known; nothing believed to kill |
| frozen_wealth | no money: creeds have equal wealth and expire with age |
| broadcast | everyone hears every creed |
| broadcast_deaf | everyone hears every creed, minus random deafness unrelated to wealth |
| no_eviction, no_schism, shuffled, no_registry | that part removed; deaths shuffled |
| evolution | taboo lists inherited by selection only |
| taboo | the plain controller: count, blame each death on its worst suspect, avoid |
| central | one pooled model with a weight for all 10,700 sets of up to three practices |
| networks | bootstrap ensemble of neural networks with Thompson sampling |

Differences from the inventor's controls, all of which make the test harder:

- The toy's broadcast also changed how strongly a creed was believed (its wealth,
  against a fixed 2.3 with gossip). Strength is now tuned for both.
- The toy's volunteers did not know which region the question was about. Volunteers
  sent into the region are the control with equal information.
- The central model had never had its exploration tuned (kill test d) and the plain
  controller had never been run (kill test e). Both are here.
- `central` and `taboo` are told that causes have at most three practices. Mortmain
  is not. Mortmain, `central` and optionally `networks` know the background risk.

## Tuning

`python -m kronos_lab.experiments.mortmain.tune`: 16 settings on seeds 0 to 2, then
the best 3 also on seeds 3 to 6, for every arm, decided by welfare. The first setting
is the default, which for Mortmain is the inventor's own tuned choice. All trials are
in `tuning.json`. `shuffled` and `no_registry` use Mortmain's settings, and all lag
arms and question arms use the settings from the sparse world.

| arm | sparse welfare, 7 seeds | mixed welfare, 7 seeds |
|---|---|---|
| mortmain | 5.96 | 3.86 |
| frozen_wealth | 5.54 |  |
| no_eviction | 5.52 |  |
| no_schism | 2.53 |  |
| broadcast | 5.89 |  |
| broadcast_deaf | 5.93 |  |
| evolution | 4.80 |  |
| taboo | 5.84 |  |
| central | 5.94 |  |
| networks | 5.69 | 5.11 |
| council |  | 4.39 |
| tolerant |  | 4.51 |

Earlier rounds, for honesty. Round 1 (24 settings, 4 + 8 seeds) showed broadcast at
5.98 against 6.00 for Mortmain, with a very weak strength of 0.03. Mortmain's space did
not contain strength, so I added it to Mortmain and its ablations and started again.
Round 2 was stopped after three arms because the machine was too busy, and the
budget was cut to the one above for every arm. In round 2 as in round 3, Mortmain's
best setting was its default. The networks are limited to 4 fits and 40 rounds per
generation so that the full run stays near 15 CPU minutes.

## Claims, frozen before the full run

Sixteen seeds from 1000. Ratios are differences of logarithms. A claim is supported
if the whole 95% interval clears the bound, and refuted if none of it does.

| kill test | claim | bound and reason |
|---|---|---|
| a | fewer deaths than `networks` | 20% fewer, as given |
| b | more welfare than `frozen_wealth` | 2%; the inventor asked for two standard errors, which any tiny effect can pass |
| b | more welfare than `broadcast` | 2%, same reason |
| c | bounty reaches AUC 0.85 in 12 generations | as given |
| c | deaths until AUC 0.85, against random volunteers | less than half, as given |
| c | the same against volunteers sent into the region | less than half; equal information |
| d | more welfare than `central` | 1%; "the lead disappears" needs a size |
| e | more welfare than `taboo` | more than 5%, as given |
| f | welfare in the mixed world, against `networks` | not lower; `council` stands for Mortmain because it was better in tuning |

On d, the inventor added "and decentralisation offers no other benefit". A small state
or readable rules do not count as such a benefit here, because no claim measures them.

Before the freeze, tuning already suggested that d, e and f would fail. The bounds were
not moved.

## Result

One full run, 16 seeds, 472 CPU seconds. Gains are differences of logarithms, except
for the AUC claim.

| kill test | claim | status | gain | 95% interval | needed |
|---|---|---|---|---|---|
| a | fewer deaths than networks | supported | 0.533 | 0.456 to 0.611 | 0.223 |
| b | wealth that moves | supported | 0.094 | 0.070 to 0.118 | 0.020 |
| b | gossip | **refuted** | 0.009 | 0.001 to 0.016 | 0.020 |
| c | bounty reaches AUC 0.85 | supported | 0.900 | 0.855 to 0.944 | 0.850 |
| c | half the deaths of random volunteers | supported | 1.370 | 0.854 to 1.887 | 0.693 |
| c | half the deaths of volunteers in the region | undecided | 0.397 | 0.027 to 0.766 | 0.693 |
| d | 1% ahead of the central model | undecided | 0.005 | 0.000 to 0.010 | 0.010 |
| e | 5% ahead of the plain controller | **refuted** | 0.028 | 0.022 to 0.033 | 0.051 |
| f | mixed causes, against networks | **refuted** | -0.114 | -0.154 to -0.073 | 0 |

Sparse world (deaths per 1000 lives; "after" is the 30 generations after the causes
change):

| arm | deaths | after | welfare | AUC |
|---|---|---|---|---|
| oracle | 30 | 30 | 6.22 | 1.00 |
| mortmain | 60 | 81 | 5.93 | 0.97 |
| broadcast_deaf | 56 | 71 | 5.92 | 0.95 |
| central | 71 | 115 | 5.90 | 0.97 |
| broadcast | 72 | 118 | 5.88 | 0.97 |
| taboo | 79 | 112 | 5.77 | 0.98 |
| networks | 102 | 124 | 5.62 | 0.96 |
| no_eviction | 136 | 266 | 5.49 | 0.94 |
| frozen_wealth | 144 | 172 | 5.41 | 0.88 |
| evolution | 219 | 260 | 4.70 | 0.78 |
| shuffled | 559 | 562 | 2.72 | 0.52 |
| no_schism | 660 | 662 | 2.23 | 0.50 |
| ignorant | 661 | 662 | 2.23 | 0.50 |

Other worlds (deaths, welfare):

| arm | mixed | additive | lag |
|---|---|---|---|
| oracle | 55, 5.73 | 53, 5.98 | 32, 6.19 |
| networks | 131, 5.10 | 98, 5.61 | |
| tolerant | 177, 4.74 | 174, 4.98 | |
| council | 218, 4.59 | 210, 4.84 | |
| mortmain | 322, 3.97 | 310, 4.23 | 96, 5.65 |
| no_registry | | | 325, 4.26 |
| ignorant | 761, 1.55 | 583, 2.78 | 731, 1.78 |

Questions about the ignored region:

| who finds out | AUC after 12 generations | seeds that reached 0.85 | deaths until then |
|---|---|---|---|
| Mortmain, bounty | 0.90 | 14 of 16 | 57 |
| Mortmain, volunteers in the region | 0.99 | 16 | 80 |
| Mortmain, random volunteers | 0.82 | 16 | 233 |
| Mortmain, nobody asked | 0.53 | 1 | 59 |
| central, bounty | 1.00 | 16 | 27 |
| networks, bounty | 0.96 | 16 | 39 |

In the two seeds where Mortmain's bounty never passed, deaths are counted to the end
of the 30 generations, which understates its cost. Bounty deaths are few because the
village soon avoids whatever it suspects, so it also stops learning there.

### What the result means

- The inventor's headline survives: fewer deaths than tuned networks in a sparse world,
  by at least 20% on 15 of 16 seeds, although tuning cut the networks' deaths from the
  toy's 141 to 102.
- Settlement and eviction do real work. Schism is indispensable.
- Gossip does not. Once a villager's strength of belief is tuned, hearing everything is
  1% worse. Random deafness that ignores wealth is as good as gossip (difference 0.25%,
  interval -0.3% to 0.8%). The toy's gap came from changing strength at the same time.
- The central model draws level on welfare once its exploration is tuned. Mortmain
  has 16% fewer deaths, but the central model answers questions with half as many.
- Most of the value is in the world, not the architecture: the plain controller blames
  each death on its worst suspect and avoids it.
- Councils do help with mixed causes (15% more welfare than Mortmain) and tolerance
  helps more, but networks beat both.
- With a registry of grandparents, the village learns causes that act two generations
  later. No claim was attached to this, and only an ablation was run beside it. A
  strong control would probably learn it as well.

### Exploratory check after the full run

`central` and `taboo` only know sets of up to three practices, so larger sets might
favour Mortmain. On tuning seeds 100 to 107, with lethal sets of two to five practices
(six of the eight have four or more) and unchanged settings, welfare was 6.19 for broadcast, 6.17 central, 6.15
Mortmain, 6.10 taboo and 6.05 networks. Mortmain had the fewest deaths (43, against 48 to
61) but no lead in welfare. This decides nothing.

## What it does not show

- Nothing about the village engine: neither the bodies nor the deaths come from it.
- The sparse world is shaped like the model: conjunctions, combined by a noisy-OR, with
  a known background risk. The mixed and additive worlds show the cost of that.
- Networks were limited in size, and lag and question arms reused sparse settings.
- Tuning was a small random search. The gaps between Mortmain, broadcast, deafness
  and the central model are smaller than what more tuning could move.
- Every arm shares one planner. Another planner could change the ranking.

## Closest prior work

As reported by the inventor, not checked again here.

- Barbu and Lay, prediction markets for classification (JMLR 2012): the market as a
  maximum-likelihood estimator with budgets as weights.
- Beygelzimer, Langford and Pennock, Kelly bettors (2012): wealth as a Bayesian update.
- Baum, an economy of idiots (ICML 1996), and learning classifier systems: populations of
  rules that hold wealth and are created and deleted.
- Shah and Meinshausen, Random Intersection Trees (JMLR 2014): shrinking whole
  observations to interactions, as schism does.
- Krafft et al. (2016): social sampling as approximate Thompson sampling.

## Reproduce

`python -m kronos_lab full mortmain` runs the frozen claims again.
