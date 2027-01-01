# The price of copying

Question: in a society that makes its own data, how much food does copying buy today, how much
understanding does it cost later, and do simple counts of coverage predict that cost?

**Answer: copying buys food and, at equal pots, costs no understanding here. The experiment is
killed**: its claim that copying costs at least 0.05 of knowledge is refuted. In short:

- **Copying buys 0.159 of food** [0.146, 0.172]: a village where all copy eats 0.52 of what the
  oracle gets, a village where nobody does 0.36.
- **It costs -0.015 of knowledge** [-0.027, -0.002] at equal pots. The heirs of the copiers know
  very slightly *more*.
- **Repeating costs knowledge, copying does not.** Pots as good as the copiers', from the same
  pits, but without repeats teach 0.068 more [0.054, 0.081]. But villages without copiers
  repeat themselves just as much: people go on cooking what worked for them.
- **Coverage predicts that one difference on average**, within the tolerance fixed beforehand.
  It is not a law: the rule fitted in one world fails in the other, and only the instrument
  that is told the form sees the difference clearly.

> **Corrected by the [independent review](#independent-review).** The verdict stands, four readings do not:
>
> - Copying costs nothing only when it is a weak habit, a look at a neighbour in about one decision of ten. People who
>   *only repeat the richest* do cost their heirs knowledge: 0.051 [0.030, 0.072].
> - "Repeating costs knowledge" is not shown in general. A reader who is not told the form learns *more* from repeats.
> - The coverage claim was too easy: a forecast that knows nothing about coverage passes it too.
> - The loss at equal time was not seen again, so the horizon of 8,964 ticks further down should not be quoted.

All numbers are shares of what the oracle eats, so food and knowledge can be exchanged one to
one. Brackets are 95% intervals over valleys.

## The idea

People in a valley cook. A pot teaches how treatments work. Those who copy the well-fed cook the
same good recipes again. That feeds them, but the hundredth equal pot teaches little. So a
village that eats well today might leave its children poor pots to learn from.

"Knowledge" is measured like this. All pits close. A newcomer gets nothing but the pots, draws
its conclusions, and cooks one recipe at each of 24 pits that nobody has seen, knowing only what
the pit looks like.

**The instrument is told the form of the rules and is not a villager.** It knows the equations of
the valley and looks for the 78 hidden numbers in them. The question is what is *in* the pots, not
what a villager would make of them.

## As built

| Part | Where |
|---|---|
| Rule for thresholds, written before tuning | `rule.py` |
| Adapter to the frozen prototype, villages, null valley | `craft.py` |
| Instrument 1 and the direct measure of information | `fitter.py`, `score.py` |
| Instruments 2 and 3 | `ordinary.py` |
| Equal pots, control sets, measures of coverage | `pots.py` |
| The linear garden | `garden.py` |
| One valley at a time, resumable | `pieces.py` |
| Frozen forecast; tuning record and power | `forecast.py`, `tuning.py` |
| Secondary checks; exchange rate; looks after the result | `checks.py`, `exchange.py`, `afterwards.py` |

**The villages.** 50 people, 6 open pits, 3,000 ticks. 0, 25, 50, 75 or 100% of the people copy
the well fed. In one more village all copy anybody, well fed or not. The villages of 0 and 100%
are the prototype's own, number for number (tested).

**Equal pots.** From every village 1,500 pots are drawn, from the same 10 or 11 pits and with the
same number at each pit. Only the choice of recipe differs.

**Control sets**, at the same pits and in the same numbers:

| | repeats as the village | few repeats |
|---|---|---|
| **as good as the village** | the village | `varied_good` |
| **random recipes** | `narrow_random` | `random` |

`changed` is the village's set with treatments altered until it is as varied as random. Nobody in
the valley could make `varied_good`: it uses the true rules.

**The garden** is a linear world. Food is condition x matrix x recipe plus noise, so the belief
after any set of pots is exact, and what a set teaches can be calculated from its design alone.

### The measuring device

1. **Noise as the world has it.** The old fitter capped what repeats teach. This one has no cap.
   It uses the world's luck and batch noise. At the true rules the squared error should be 1. It is
   0.95 for recipes cooked once, 1.00 for 2 to 99 repeats and 1.09 to 1.12 for more (12 tuning
   valleys, `instrument.json`).
2. **The old cap does not matter.** With a floor of 0, 0.03, 0.1 or 0.3, copying costs -0.099,
   -0.079, -0.130 and -0.050 (12 tuning valleys, about ±0.09 each): never a cost.
3. **A direct measure.** What one more pot of a new recipe at a new pit would still teach, in nats,
   at the true rules. Lower means that more is known. It asks about food, because food cannot
   fix the hidden numbers themselves.
4. **Instrument 2** gets the form and the raw pots, not merged, and follows the slope of a plain
   squared error. **Instrument 3** is a small neural net that is not told the form.
5. **Not in the pots, or not found?** The search was also started at the truth.

Only 28 to 46% of the 6 random starts end near the best one, so a further search follows. It
still ends above a search started at the truth: by 0 to 5.5 units of misfit in the median, by 3 to 18
on average, because it sometimes misses badly. **The search is not perfect.**

## Thresholds and power

`rule.py` was committed before tuning (0193820). The smallest effect worth claiming is 0.05. The
forecast may leave unexplained at most half of the cost seen in tuning. The number of valleys must
make every interval at most half a threshold wide each way.

Changes made on tuning valleys, before anything was frozen:

- **12 valleys of a first design** gave a cost of copying of 0.044 ± 0.086, too small to test a
  forecast on, and a cost of sameness of 0.109 ± 0.077. The forecast is therefore tested on the
  price of *sameness* (`varied_good` against the copiers). **This is not the question we began
  with**, which was the price of copying.
- Arms that carry claims are drawn four times per valley.
- **16 valleys of the final design** (seeds 0 to 15) gave these spreads of one paired difference:

| Claim | mean | spread | threshold | valleys needed |
|---|---|---|---|---|
| food | 0.148 | 0.083 | 0.05 | 48 |
| cost of copying | -0.037 | 0.107 | 0.05 | 72 |
| cost of sameness | 0.066 | 0.097 | 0.05 | 64 |
| what the forecast leaves | 0.013 | 0.119 | 0.032 | **216** |

**Dropped to stay within 6 CPU hours:** the sizes 500 and 5,000 pots altogether, and all arms that
carry no claim after the first 48 Craft valleys. When we froze the claims we already expected the
cost of copying to be refuted.

## Result: killed

One run, 216 valleys, lab seeds 1000 to 1215, 6.0 CPU hours. Two valleys computed again gave
identical numbers in both worlds. The 12 valleys of the first hint were not used.

| Claim | Needed | Gain [95% interval] | Status |
|---|---|---|---|
| Copying buys food | 0.05 | 0.159 [0.146, 0.172] | supported |
| Copying costs knowledge at equal pots | 0.05 | **-0.015 [-0.027, -0.002]** | **refuted** |
| Sameness costs knowledge at equal success | 0.05 | 0.068 [0.054, 0.081] | supported |
| Coverage: the cost of sameness is not larger than forecast | -0.032 | -0.012 [-0.026, 0.002] | supported |
| Coverage: it is not smaller than forecast | -0.032 | 0.012 [-0.002, 0.026] | supported |

Means over the first 48 valleys, where every arm was studied:

| Set of pots | food in the run | distinct of 1,500 | knowledge | near good food | odd recipes | still open, near (nats) | knowledge, all pots of the run |
|---|---|---|---|---|---|---|---|
| 0% copy | 0.351 | 313 | 0.573 | 0.602 | 0.435 | 0.597 | 0.641 |
| 25% | 0.388 | 322 | 0.554 | 0.622 | 0.437 | 0.547 | 0.647 |
| 50% | 0.437 | 325 | 0.575 | 0.630 | 0.435 | 0.536 | 0.644 |
| 75% | 0.475 | 317 | 0.562 | 0.610 | 0.435 | 0.545 | 0.643 |
| 100% | 0.512 | 303 | 0.591 | 0.621 | 0.434 | 0.556 | 0.587 |
| all copy anybody | 0.505 | 308 | 0.577 | 0.616 | 0.433 | 0.567 | |
| random | | 1,034 | 0.604 | 0.634 | 0.433 | 0.392 | |
| random, repeated | | 303 | 0.503 | 0.546 | 0.427 | 0.618 | |
| village, changed | | 1,034 | 0.614 | 0.650 | 0.438 | 0.360 | |
| varied and good | | 1,034 | 0.640 | 0.682 | 0.429 | 0.249 | |
| told the rules | | | 0.775 | | | | |
| no pots | | | 0.220 | | | | |

- **Why copying costs nothing.** A village without copiers has 313 distinct pots in 1,500, a
  village of copiers 303. Repeating is what well-fed people do, with or without neighbours.
- **The direct measure agrees**: over all 216 valleys the copiers' pots leave 0.045 nats *less*
  open [0.026, 0.064].
- **Good pots seem to teach more than random ones.** With equal repeats, the copiers' pots beat
  random recipes by 0.089 [0.048, 0.130]. This is above zero but not decided against 0.05.
- **Whom one copies hardly matters**: copying anybody gives 0.015 less knowledge [-0.015, 0.044]
  and 0.008 less food [-0.003, 0.018].
- **Odd recipes do not separate the sets by food.** On a menu of 40 random recipes all score 0.43
  to 0.44. The direct measure does see a difference there: 0.12 nats open for villages, 0.06 for
  random recipes.
- **Null valley:** where treatments act differently at every pit, pots teach nothing that carries
  over. They *harm* by 0.06 in Craft and 0.16 to 0.19 in the garden, because the reader believes in
  rules that do not exist. No gain appears, as required.

### At equal time

The heirs of the 100% village, given all of its about 17,000 pots, know 0.054 less [0.003, 0.105]
than those of the village without copiers. **This is not decided**: it is above zero, but not
clearly above 0.05. Three things speak for caution: the other shares show no loss (-0.007 to
-0.003), tuning gave -0.025, and the direct measure sees hardly any difference (0.016 nats
[-0.008, 0.040]). It may be a fault of the search on this one set. It deserves its own test.

### The other instruments do not confirm the cost of sameness

| `varied_good` minus the copiers, 48 valleys | gain |
|---|---|
| Instrument 1, the same 48 valleys | 0.048 [0.019, 0.078] |
| Instrument 1, started at the truth | 0.019 [-0.016, 0.054] |
| Instrument 2, raw pots, told the form | 0.013 [-0.043, 0.070] |
| Instrument 3, neural net, not told the form | **-0.083 [-0.128, -0.038]** |
| Direct measure, 216 valleys (minus: more is known) | -0.291 nats [-0.319, -0.263] |

The information is in the varied pots without doubt. Whether it becomes food depends on the
reader. **A net that must find the form by itself does better with the village's narrow pots.** So
"sameness costs knowledge" holds for this instrument and is not a general fact about learners.
Copying costs no knowledge with any of them: -0.012 [-0.064, 0.040] for instrument 2, -0.027
[-0.064, 0.010] for the net, -0.047 [-0.090, -0.004] from the truth.

### Does coverage predict the cost?

The forecast is a weighted sum of seven counts, fitted on 16 tuning valleys and frozen: pots,
distinct pots, pits, pots per pit, spread over treatments, order pairs, share of good pots.

- **For the one difference we claimed: yes, on average.** It forecasts 0.056 of the 0.068.
- **For the averages of the ten sets: well.** It explains 0.87 of them, the count of distinct pots
  alone 0.55. That count cannot see that random repeated recipes teach less than the village's.
- **For a single valley: poorly.** It explains 0.17 [0.06, 0.27] of the differences between sets.
  Our own measuring noise would allow at most about 0.45.
- **"Fully" is not shown.** The interval allows it to miss up to 0.026 of 0.068, over a third.
- **There is no common law.** The rule from Craft explains -0.17 of the differences in the garden,
  the garden's rule -0.36 in Craft: worse than saying "all equal". Even the signs of some weights
  differ. Only "more distinct pots, more knowledge" carries over (0.69 and 0.09).

The ceiling, the arm averages and the exchange of rules were computed after the result was known
(`afterwards.py`) and carry no verdict.

### The linear garden

| | Craft | garden |
|---|---|---|
| Copying buys food | 0.159 [0.146, 0.172] | 0.038 [0.034, 0.041] |
| Copying costs knowledge | -0.015 [-0.027, -0.002] | 0.004 [0.001, 0.007], calculated 0.007 |
| Sameness costs knowledge | 0.068 [0.054, 0.081] | 0.076 [0.073, 0.080], calculated 0.074 |
| Repeated village pots against repeated random ones | +0.089 [0.048, 0.130] | **-0.029 [-0.032, -0.026]** |
| Left by the coverage forecast | 0.012 [-0.002, 0.026] | 0.020 [0.016, 0.023] |

Two findings hold in both worlds: copying costs almost nothing at equal pots, and sameness costs
about 0.07. One does not: in Craft good pots teach more, because raw food says nothing. In the
garden every pot says equally much, and good pots are only narrow. In the garden the forecast
passes, but its miss of 0.020 is real.

## The exchange rate

A village copies for 3,000 ticks, then all pits close and its heirs live on what its pots taught.
How long until the lost food has eaten up the lead? (48 valleys.)

| Copiers (Craft, all pots of the run) | food bought | knowledge lost | repaid after |
|---|---|---|---|
| 25% | 0.037 | -0.007 [-0.030, 0.016] | no loss seen (never in 72% of draws; at the earliest 6,663 ticks) |
| 50% | 0.086 | -0.004 [-0.043, 0.033] | no loss seen (never in 55% of draws; at the earliest 7,766) |
| 75% | 0.124 | -0.003 [-0.043, 0.036] | no loss seen (never in 53% of draws; at the earliest 10,299) |
| 100% | 0.161 | 0.054 [0.007, 0.106] | **8,964 ticks** [4,572, 67,565] |

"Draws" are 10,000 new samples of the valleys; "at the earliest" is the lower end of their 95%
interval. **So for 25 to 75% the horizon is not known, only that it is long.** The last row
rests on the undecided loss above. At equal pots the 100% village is never overtaken (99% of the
draws). In the garden, with all pots, it is overtaken after 4,663 ticks [2,409, 87,757]. Its run
lasted 375.

## Limits and doubts

- **"Copying" here means copying recipes for people who also repeat themselves.** In a world where
  loners keep exploring, copying could still cost knowledge.
- The claims hold for 1,500 pots. Smaller and larger equal sets were dropped.
- The search does not always find the best account of the pots, and it falls short by different
  amounts for different sets (help from the truth: 0.023, 0.052 and 0.023 for 0%, 100% and
  `varied_good`). A part of the cost of sameness is "not found", not "not there".
- 1,500 drawn pots are not a society's memory. Nobody in the valley reads them this way.
- The garden buys so little food by copying (0.038) that it is a weak test of the exchange rate.
- `varied_good` holds the share of good food equal, but other things may differ.
- The forecast was tested on one pair of sets with a claim, not for all pairs.
- Both worlds were built by the authors.

## Run it

```bash
python -m pytest tests/lab/test_price_of_copying.py
export PRICE_OF_COPYING_PIECES=some/folder
python -m kronos_lab.experiments.price_of_copying.pieces some/folder 1000 1216   # 6 CPU hours, resumable
python -m kronos_lab full price_of_copying
python -m kronos_lab.experiments.price_of_copying.checks judge
python -m kronos_lab.experiments.price_of_copying.exchange
python -m kronos_lab.experiments.price_of_copying.afterwards
```

## Independent review

By a reviewer who did not build it. Code `review.py`, tests
`tests/lab/test_price_of_copying_review.py`, every valley in `review_runs.jsonl`, tables in
`review.json`. Claims, result and the author's code are unchanged.

**The verdict "killed" stands. Its meaning is narrower than the page says.**

1. Looking at neighbours costs no knowledge. This holds with every instrument, and on average over
   eight changed worlds.
2. **It is not true of copying in general.** People who simply cook what the richest person cooked
   last do cost their heirs knowledge: 0.051 [0.030, 0.072].
3. The cost of sameness is real for a reader told the form and has the **opposite sign** for an
   exact reader that is not.
4. The coverage claim is no test of coverage. A forecast that holds no coverage at all passes too.

### Order of work

In git, the rule (0193820) comes before tuning, the claims (b19d887, 13:50) before the first
held-out piece (13:55). Tuning files and scripts use lab seeds 0-15, 100-115 and 200, the full run
1000-1215. The code that made the pieces is the committed code. No overlap was found.

### The author's own code on fresh valleys

Lab seeds 2000-2039. One of the 40 (2018) **crashed**: a matrix in `fitter.cloud` was not positive
definite. The other 39:

| | author, 216 valleys | fresh, 39 valleys |
|---|---|---|
| copying buys food | 0.159 [0.146, 0.172] | 0.190 [0.157, 0.222] |
| copying costs knowledge | -0.015 [-0.027, -0.002] | -0.022 [-0.057, 0.012] |
| sameness costs knowledge | 0.068 [0.054, 0.081] | 0.061 [0.033, 0.089] |
| left by the forecast | 0.012 [-0.002, 0.026] | 0.012 [-0.018, 0.041] |

### Pots or fitter? Two instruments of our own

*Told the form:* 600 random valleys are moved towards the pots together, then the best walk
downhill. On average it ends lower than a search started at the truth, or up to 6 units above it; the
author's ends 3 to 18 above. *Not told:* a Gaussian process over recipes and looks. Its
answer is a formula, so it has no search that could fail. Villages and control sets are written
anew. Below, `varied` means that **every** pot is another recipe, equally good.

| Fresh valleys, equal pots | told the form | not told |
|---|---|---|
| copying costs, 200 valleys | 0.002 [-0.014, 0.017] | -0.023 [-0.034, -0.011] |
| sameness costs, 200 valleys | 0.050 [0.032, 0.067] | **-0.087 [-0.103, -0.070]** |
| copying costs at equal time, 40 valleys | 0.005 [-0.029, 0.039] | -0.009 [-0.040, 0.021] |
| copying costs with 300 pots, 40 valleys | -0.014 [-0.054, 0.026] | -0.038 [-0.081, 0.004] |

- **The open loss at equal time (0.054) is not seen again.** Here it is refuted against 0.05. The
  horizon of 8,964 ticks should not be quoted.
- We expected a better search to remove most of the cost of sameness. **We were wrong**: it stays,
  a little smaller. Whether it reaches 0.05 is undecided with our instrument.
- A search started at the truth is no clean measure of "what is in the pots": it is handed the right
  account of several possible ones. With 300 pots it sees a cost of sameness of 0.098
  [0.056, 0.140] where the honest search sees -0.026 [-0.078, 0.027].

### "All copy" is a weak dose

The prototype's copiers look at a neighbour in about a tenth of their decisions and go on trying
things as before. So copying hardly changes what is cooked, and "copying costs nothing" follows
almost from the set-up. The prototype has another copier, `CopyRich`: it repeats what the richest
person cooked last, and varies it one time in ten. In 1,500 pots it leaves 139 distinct ones,
where loners leave 287.

Forty valleys gave a first hint (0.056 [0.010, 0.103]). The question was written down after the
first 20 of them and put to 160 valleys of its own:

| `CopyRich` against loners, 160 valleys | |
|---|---|
| buys food | 0.079 [0.054, 0.103] |
| costs knowledge, told the form | **0.051 [0.030, 0.072]** |
| the same, search started at the truth | 0.020 [0.001, 0.040] |
| costs knowledge, not told | 0.016 [-0.000, 0.033] |

A cost above zero, **undecided against 0.05**. It is not caused by villages that shrink: where at
least 90% of the places were filled it is 0.043 [0.020, 0.066]. At equal time it is 0.031
[-0.011, 0.073] (40 valleys), so no horizon can be given. `CopyRich` also has no memory of its own
while it copies, so this compares two habits and not one switch.

### Is it repetition?

The page says "what costs knowledge is repetition". `varied_good` also cooks recipes far from the
village's. We split the two at equal success (40 valleys, told the form):

| Craft | repeated as in the village | every pot different |
|---|---|---|
| close to the village's recipes | 0.610 (the village) | 0.636 |
| far from them | 0.638 | 0.643 |

Each step is small and undecided; repeating costs 0.005 [-0.028, 0.037] among far recipes and 0.025
[-0.023, 0.073] among close ones. So in Craft this is **not shown**. In the garden both count:
spreading the repeated recipes, with not one repeat fewer, gives back 0.033 of 0.076.

### Does coverage predict it?

- **The claim was too easy.** The forecast was fitted on tuning valleys that contain the very pair
  it is tested on. The plain tuning mean, which knows no coverage, leaves 0.002 [-0.012, 0.015] and
  passes better than coverage (0.012).
- From valley to valley the frozen forecast and the real cost do not go together at all
  (correlation -0.00). Much of that is measuring noise.
- In its favour: fitted without `varied_good` and `changed`, seven counts still pass (0.010
  [-0.004, 0.023]). Distinct pots alone then fail (0.046 [0.032, 0.060]).
- On a pair nobody had fitted, `CopyRich` against loners, the frozen rule "distinct pots" says 0.039
  and 0.052 is found; left 0.014 [-0.005, 0.033]. For our `varied` it says 0.082 and 0.050 is
  found, but there it is stretched beyond the numbers it was fitted on.
- **A better count?** We tried one that knows what treatments do in general and no result: how much
  the pots would settle about good recipes at new pits. In the garden it is exact and orders all
  sets. In Craft it is no better than distinct pots (0.12 against 0.14 of the differences inside
  valleys). For the reader not told the form, no count explains more than 0.06.

### Other worlds

12 valleys each, so single worlds decide little. Sameness is `varied` minus the village.

| World | copying buys food | copying costs, told | sameness costs, told | sameness costs, not told |
|---|---|---|---|---|
| soft regimes (1 for 4) | 0.148 | -0.025 | 0.060 | -0.070 |
| sharp regimes (12) | 0.145 | -0.041 | -0.040 | -0.113 |
| little luck (0.08 for 0.2) | 0.184 | 0.022 | 0.008 | -0.129 |
| much luck (0.5) | 0.150 | 0.028 | 0.061 | -0.131 |
| 5 treatments (for 6) | 0.117 | -0.085 | 0.010 | -0.026 |
| 8 treatments | 0.130 | -0.031 | 0.086 | -0.088 |
| pits close 4 times faster | 0.142 | -0.031 | 0.008 | -0.135 |
| pits close 4 times slower | 0.235 | -0.035 | 0.087 | -0.105 |
| **all eight, by valley seed** | | **-0.025 [-0.051, 0.001]** | 0.035 [-0.006, 0.076] | -0.100 [-0.138, -0.061] |

Food is bought everywhere. Copying costs 0.05 nowhere on average. Under sharp regimes and with
little luck our search misses the truth badly on `varied` (65 and 72 units), so those two cells for
sameness mean little.

**Null valley:** pots of no set help a reader told the form (-0.04 to -0.06). Nothing appears.

### The linear garden, calculated

On 48 fresh valleys the pits and recipes of the author's villages went into our own arithmetic, with
rules and noise drawn at random and no pot cooked. Copying costs 0.007 [0.006, 0.008] and sameness
0.076 [0.073, 0.078]. The author calculated 0.007 and 0.074. **They agree.** One small caution: the
recipes were chosen by people, or by us, who had seen or knew the valley. The formula ignores that,
and the cooked pots show it: 0.802 against 0.778 for far repeated recipes.

### What is new after the earlier work

Ten new searches with general words. Nature, the public copy of Jia and colleagues, and ar5iv are
blocked here; **Jia and colleagues was again seen only in summary.**

- Jia and colleagues 2019 (summary): popular reagents follow a law known from social influence,
  and a smaller random set teaches a model more. That is our sameness result, in real data.
- Bastani, Bayati and Khosravi, https://arxiv.org/abs/1704.09011 (introduction and assumptions read).
  **Missing from our list and close.** If situations vary enough, pure greed yields data
  good enough to learn from. This is the known form of "a village's ordinary diet is good enough
  because pits change". Raghavan and colleagues, https://arxiv.org/abs/1806.00543 (abstract), say
  the same about the cost that some users lay on others.
- Schweighofer and colleagues, https://arxiv.org/abs/2111.04714 (method and results read): unique pairs at
  equal size, normalised; some learners need them and some do not. So "it depends on the reader"
  is known as well. They test no forecast on unseen cases and no unseen worlds.
- Jin and colleagues, https://arxiv.org/abs/2012.15085 (abstract): how good a learner can be,
  bounded by the data themselves rather than by a count.
- Charton and Kempe, https://arxiv.org/html/2410.07041v1 (parts, through the fetch tool): at equal training,
  repeating a small set can *help* a network. It warns against "repeats teach nothing".
- Banihashem and colleagues, https://arxiv.org/abs/2602.05835 (abstract): societies of selfish learners explore too little.

**Left as possibly new, and small:** a measured split between two habits of copying in a society
that makes its own data. Looking at others while still trying things buys food and costs nothing.
Repeating the richest buys less food and costs knowledge. We found no such
measurement, in one evening. It is a result about one built world, not about machine learning.

### The strongest honest sentence

> In this built world, people who sometimes look at a well-fed neighbour but go on trying things eat
> 0.16 more of the best possible food and leave pots that teach a reader told the form as much as
> those of people who never look (difference 0.002 [-0.014, 0.017], 200 valleys); people who only
> repeat the richest leave pots that teach it less (0.051 [0.030, 0.072], 160 valleys).

### Limits of this review

- Our list of comparisons was incomplete in the first commit, through a failed edit, and completed
  minutes after the run had begun, before any output was opened.
- The villages and the best-recipe search are the prototype's. A fault there is a fault here.
- The changed worlds share 12 valley seeds and were not powered. The random set and the four
  corners have 40 valleys.
- The author's sizes differ slightly from ours: `varied` has 1,500 distinct pots, `varied_good` 1,034.
- No world that the project did not build was tried.
