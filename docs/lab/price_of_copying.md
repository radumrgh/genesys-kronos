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
