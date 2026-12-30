# Mortmain (dead hand)

**Question:** can a civilisation learn what no individual can live to learn?

**Verdict:** pending. The claims below were frozen before the full run.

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

Pending.
