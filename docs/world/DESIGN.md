# The new Kronos world: Craft

> **Status: a proposal.** Nothing of it is built into Kronos, and building waits for the owner's word.

## In plain words

**What it is.** Fifty people live in a valley where the only food is a root that is almost worthless raw. It becomes good food after two to five treatments (think of drying, soaking, grinding) in the right order and strength. Nothing shows until the pot is eaten. The pits the roots come from run out, and new pits hold roots that need other recipes. The way the treatments work in that valley never changes.

**Why it is worth building.** There are two kinds of knowledge in it. *Recipes* are quick to copy and expire within a lifetime or two. *Principles*, how treatments work here, last for ever but are hard to see. We measured what each is worth, on a scale where acting at random is 0 and knowing everything is 1:

| Village | Score |
|---|---|
| Best fixed rule, no memory | 0.06 |
| Everybody learns alone | 0.33 |
| Everybody may watch a neighbour's cooking | 0.58 |
| One free, perfect, shared memory of every pot ever eaten, plain averages | 0.66 |
| The same memory with a neural net on top | 0.72 |
| Everybody is told the principles, and remembers nothing at all | 0.72 |
| Told the principles, with a shared memory of each pit | 0.94 |

So understanding alone, with no memory of any pit, is worth as much as the best use we could make of a perfect memory of everything. Together with a shared memory of each pit it takes the village almost to the top. The room above the simple methods is therefore real, and understanding is what fills it. No learner of ours gets there by itself. The question this world puts is: **can a society of learners come to hold principles, or does it only ever hold recipes?**

**Is it ready?** Ready for research on knowledge. Not ready for research on survival. Six of the eight requirements pass clearly on 24 fresh valleys, and two pass with a reservation:

- *Written records* are possible, cost work and wear away, but they add nothing where people can simply watch each other.
- *Not solved by a simple method* holds, but only just: the strongest one, which is given a free and perfect shared memory, reaches 0.74 against a limit of 0.80, and 0.80 on twelve further valleys (section 16).

One fault is not covered by any requirement, and we found it late: **food is too plentiful once people share.** In a watching village about two thirds of the food feeds nobody. The old village had the same fault. We tried to repair it twice and failed: the change that makes food matter to a village kills the people who learn alone. Until that is solved, this world can measure what people know, not whether knowing keeps them alive.

**What we tried and left out.** The review proposed adding distance between people and hidden differences between bodies. We built both. Distance broke a requirement and did not make writing useful. Hidden differences changed nothing: people who were told exactly whose experience applied to them did no better than people who trusted everyone. Neither is in the design.

**What happens next.** A cheap check comes first: can any learner that is not told the shape of the hidden process pick up the principles from what a village eats? If none can, the central question cannot be asked in this form, and we should know that before building any new kind of mind.

---

## 1. Status

Specified here: CRAFT version 3 with one change (`fixed_pits`, section 4). It is a running prototype of about 140 lines in `prototype/world.py`. With its added switches off it reproduces version 3 bit for bit (`reg.py`).

Numbers without a source are from `final.jsonl`: stage `base`, seeds 6000-6023, 10,000 ticks, scored over ticks 4,000-10,000, 95% t intervals over paired seeds. World, controllers and pass rules were frozen first; two later changes of plan, the withdrawn store version and 12 more seeds for two arms, are recorded with their reasons (`FROZEN.txt`). Tuning seeds were 100-107. Where 12 or 6 seeds were used, the text says so.

## 2. What a person must do to live

A person burns 0.01 energy per tick, starts life with 1, can hold 3, and dies at 0 or of age at 1,000-1,400 ticks. One pot takes 6 ticks plus one per treatment. Eight ticks of life cost 0.08; a raw pot gives about 0.03. So a person who cannot cook starves. A person with more than 2 energy pays 1 to fill an empty place with a child, who knows nothing.

How people die, on 8 of the same seeds (`economy.py`):

| | Fixed rule | Alone | Watching | Oracle |
|---|---|---|---|---|
| Deaths from hunger | 59% | 10% | 5% | 0% |
| Food made that no body can hold | 21% | 54% | 68% | 80% |

The first line says that knowledge decides life and death at the bottom of the scale. The second says that it stops doing so well before the top.

## 3. What there is to know, and why nobody learns it alone

| Layer | Lasts | How it is learned |
|---|---|---|
| How six treatments act in this valley, in each of two regimes | for ever | only by comparing many pots across pits |
| The hidden condition of each pit (4 numbers, 2 of them roughly visible) | until the pit closes, about 850 ticks when everyone digs there | by cooking there |
| Good recipes at each pit | the same | by cooking there, or from others |

There are 271,453 possible recipes (12 treatment-strengths, up to 5 steps), and a person eats about 150 pots in a life.

**How many pots teach the principles?** A fitter that is *told the form* of the hidden process, but not its numbers, was given n pots. Its result was then used by villagers who learn nothing about single pits (`principles.py`, 12 seeds, 6000-6011):

| Pots given to the fitter | Score |
|---|---|
| One lonely life (100-150 pots) | 0.206 [0.096, 0.315] |
| First 1,500 pots of a watching village | 0.255 [0.116, 0.395] |
| First 15,000 pots of a watching village | 0.547 [0.373, 0.720] |
| 1,500 pots of random recipes | 0.413 [0.237, 0.590] |
| Up to 15,000 pots of random recipes | 0.626 [0.498, 0.753] |
| The true principles | 0.690 [0.576, 0.804] |

Three things follow. One life is far too short: it gives less than learning recipes alone (0.33). The first 3,000 ticks of a whole village do contain most of the principles, for someone who knows what to look for. And 15,000 pots are not a guarantee: single valleys range from 0.05 to 0.91.

Whether varied cooking teaches more than a village's own diet is open. At 15,000 pots the difference is 0.079 [-0.033, 0.191].

## 4. The rules

Time is in ticks. All constants are in `Cfg`.

**Hidden process.** A batch of root has a condition x of 4 numbers. Treatment k at strength d (0.6 or 1.3) does

    g = sigmoid(beta * (G[k].x - H[k]))          which regime the batch is in
    x = x + d * (g * B[k] + (1 - g) * B2[k])     what the treatment does in that regime
    food = 0.03 + (1 + |x|^2 / width^2)^-2       times luck; the good condition is x = 0

G, H, B and B2 are the principles: 78 numbers, drawn once per valley as a common part (the same in all valleys, so instinct may know it) plus a strong local departure.

| Constant | Value | Reason, and what was measured |
|---|---|---|
| Treatments, strengths, steps | 6, 2, 5 | Three strengths made isolated learning barely pay; two did not |
| `phys`, local departure | 1.2 | With smaller departures the fixed rule reached 0.25-0.29; now 0.06 |
| `raw`, distance of a raw root from food | 1.8 | Nearer roots made eating raw or after one step a trap that learners never left |
| `width`, how exact the end must be | 1.8 | At 1.26 the gain of learning alone falls to 0.16. At 2.34: free shared net 0.814 [0.754, 0.874] on 6 seeds, so **G4 would fail**; watching 0.692 |
| `beta`, sharpness of the regime change | 4 | Not varied |
| `spread` between pits; `batch` noise; `luck` | 0.5; 0.12; 0.2 | Not varied |
| Open pits | 6 | Not varied |
| `stock`, pots in a new pit | 4,500 (x 0.5-1.5) | At 3,000 know-how expired too soon and G5 failed. At 8,000 a shared table reached 0.84 late in the run |
| `flood`, chance per tick | 1/8,000 | Same tuning as `stock` |
| Pits at the start | partly used | With all pits new, the first run never saw one close, and G4 passed for the wrong reason |
| `fixed_pits` | on (new) | The n-th pit now has the same size and flood day in every arm. Before, these came from the random stream that also served cooking, so arms of one seed met pits of different size and life. No probability in the rules changes |
| Digging; treating; eating | 5; 1; 1 | Dearer digging makes longer recipes worth their steps. G1-G3 hold at 4 and at 7 |
| Watching | 1 tick, strength misread 25%, amount +-25% | G3 holds at 17.5% and 32.5% misreading |
| Tablet: writing; reading | 6; 1 | Shaping, marking and firing |
| Tablet wear | 1/250 per mark and tick, 40 stands | Weather. Readers find a quarter of the marks gone |
| Life | 1,000-1,400 | Longer lives were needed for isolated learning to pay |
| `burn`; `emax`; child costs; child needs | 0.01; 3; 1; 2 | **Not satisfactory**, see section 10 |
| Migrants | 0.004 per tick and empty place, only when nobody can afford a child | Prevents permanent extinction |

The +-30% checks of `phys`, `width`, `stock`, misreading and digging come from the review: version 3, 6 seeds each. G1, G2, G3 and G6 held on the mean in all ten settings.

## 5. What a person can see and do

One call: `news, born = world.step(kind, arg, note)`.

| Action | Argument | Result |
|---|---|---|
| rest | | nothing |
| gather | pit | after 5 ticks holds a fresh root from it |
| work | treatment and strength | changes the root in hand; nothing is seen |
| finish | | eats. Learns: look of the pit, pit, own recipe, food obtained |
| watch | person | sees that person's last pot: look, pit, recipe (strengths may be misread), food (roughly) |
| write | look, pit, recipe, claimed food | a tablet, which may say anything |
| read | tablet | what is left of it; worn marks are shown as worn |

Always visible: who is alive, busy, how old and how well fed; the open pits and their look; which pit a person's last pot came from; which tablets stand. The look is two of the four hidden numbers with noise 0.25.

Never visible: x, G, H, B, B2, the stock of a pit, the true quality of another's pot. In the prototype controllers get an `Eyes` object that raises an error for anything not on a list. All rivals except "Copy the richest" run through it, so none of them can read a hidden quantity; the watching village gives the same result to the last digit with and without it. This matters: the rival world "Society" returned everybody's exact complaint by mistake, and that alone was worth 0.07.

One thing leaks by the rules themselves: how well fed people are is visible exactly, so whoever compares two ticks can work out the food of a neighbour's pot, unless it filled them up. It is worth nothing to a watcher ([README.md](README.md)), and rounding it would change every recorded number.

`Eyes` filters by kind of fact. The production version should also hand each person only their own memory.

## 6. The score

    raw   = food made per place and tick, empty places counting as 0
    score = (raw - random) / (oracle - random), per seed, then averaged

This is work done, not mood. Resting makes nothing. Food is counted whether or not a body can hold it. That is a choice, and section 10 says what is wrong with it. Report next to it: population, deaths from hunger, children.

**1 is not the ceiling.** The oracle knows every pit and pays nothing for finding out, but it plans no further than the best pit now. Villagers told the principles even beat it in single valleys. For a mind that must find out about each pit, the practical ceiling is `told_pooled`, 0.935 [0.920, 0.950]. So the scale is honest nearly to its top, and the gap above the best simple rival (0.193 [0.150, 0.236]) can be closed.

**Opening score**, a second measure made for principles: food in the first 100 pots at a pit the village has never seen, as a share of the oracle's recipe there. Old recipes help there only as far as the new pit resembles an old one; principles help at any pit.

It counts pits opened after tick 2,000 that gave at least 1,200 pots. This is what `kronos_world` reports as `opening`, and every threshold on the opening score in section 12 means this number. Seeds 6000-6011 (`opening-6000-6011.jsonl`, next to this document):

| | First 100 pots | Pots 1,001-1,200 | First 100, every new pit that gave 100 | First 100, as first published |
|---|---|---|---|---|
| Fixed rule | 0.182 [0.141, 0.224] | 0.182 [0.140, 0.223] | 0.181 [0.140, 0.222] | 0.18 [0.14, 0.22] |
| Alone | 0.316 [0.273, 0.358] | 0.422 [0.371, 0.473] | 0.307 [0.262, 0.352] | 0.31 [0.26, 0.35] |
| Watching | 0.566 [0.485, 0.648] | 0.686 [0.625, 0.747] | 0.538 [0.462, 0.613] | 0.52 [0.45, 0.59] |
| *Free shared table* | 0.484 [0.408, 0.559] | 0.719 [0.654, 0.784] | 0.462 [0.394, 0.530] | 0.48 [0.40, 0.55] |
| *Told the principles, no memory* | 0.767 [0.706, 0.827] | 0.768 [0.708, 0.828] | 0.769 [0.708, 0.830] | 0.76 [0.70, 0.82] |

*Corrected on 2026-12-31.* The last column is what this section said before. Its script (`opening.py`) also counted pits dug before tick 2,000 if they had given 1,200 pots by then, mostly the first pits, opened by people who knew nothing. The correction came before any experiment used the score.

A perfect memory of every recipe opens a new pit worse than watching does, by 0.082 [0.039, 0.126]. **This is not a sign of principles**, as an earlier version of this page said. The shared table was set to try variations in nearly half of these pots, the watchers in a quarter. On eight tuning valleys, watchers with the table's habit opened new pits worse too (-0.065 [-0.123, -0.008]), and with equal habits the two did not differ measurably (+0.009 [-0.038, 0.057]). That is a hint, not a frozen test. Compare opening scores only between arms that experiment equally often, or report the trial pots apart.

*A weakness.* Nearly half of the new pits (410 of 911 in these 60 runs) do not give 1,200 pots before the run ends or they close. Counting every new pit that gave 100 pots lowers watching by 0.028 [0.001, 0.055] and the shared table by 0.022 [0.001, 0.043]; the others hardly move. So report `opening_any`, the third column, next to the score. A claim that holds for only one of the two is not safe.

## 7. Records, teaching, reproduction

**Records.** Tablets cost 6 ticks, stand in a limited space and lose marks to weather. In a village that uses only tablets they take about 7% of working time and are worth +0.22 over learning alone. In a village that can watch, adding them changes the score by -0.016 [-0.034, 0.002]. The reason is plain: the last pot at every door is a fresh, free record. **Do not claim that writing matters in this world.**

A tablet has the format of one recipe. It cannot state a principle except as an example. Whether it should carry free marks is a decision to take before the experiment that needs it.

**Teaching** is watching: nobody teaches on purpose, and it costs the watcher only. Nothing is gained by hiding knowledge and nothing is lost by sharing it, so this world says nothing about secrecy or honesty.

**Reproduction.** A child takes an empty place. Its parent is drawn at random from those who can pay. It inherits nothing in its head. A controller that wants inheritance uses `born(child, parent)`, and must say what passes and at what cost.

## 8. The requirements, measured

"Firm" means that the whole interval clears the line.

| | Requirement | Result | Verdict |
|---|---|---|---|
| G1 | Fixed rule at most 0.4 | 0.061 [0.020, 0.103] | pass, firm |
| G2 | Learning adds 0.15 | +0.268 [0.225, 0.311] | pass, firm |
| G3 | Others add 0.15 | +0.254 [0.196, 0.313]; watchers ate 11% fewer pots | pass, firm |
| G4 | Simple social learners at most 0.8 | strongest, a free perfect memory with a net ensemble: 0.742 [0.687, 0.797] | pass, by a hair; on 12 further seeds 0.796 [0.755, 0.837], see section 16 |
| G5 | A life is too short | see below | pass, firm |
| G6 | Records possible, not free or perfect | alone +0.218 [0.158, 0.278]; with watching -0.016 [-0.034, 0.002] | pass, but redundant |
| G7 | 30 CPU seconds per 1,000 ticks | world 0.3; watcher 0.7; table 3.4; heaviest rival 10.0 (worst 11.5) | pass, firm |
| G8 | No reward for standing still | resting makes no food | pass by construction |

**G5** was tested more strictly than before. Seven of the fifty people in a watching village cannot watch. They dig the same pits on the same days. By age, in 200-tick bands (food per head, normalised):

| Age | 0 | 200 | 400 | 600 | 800 | 1,000 | 1,200 |
|---|---|---|---|---|---|---|---|
| Cannot watch | 0.20 | 0.35 | 0.41 | 0.44 | 0.45 | 0.47 | 0.46 |
| Neighbours | 0.44 | 0.63 | 0.67 | 0.68 | 0.67 | 0.67 | 0.66 |

At their best age they are 0.194 [0.127, 0.261] below neighbours of the same age, and 0.143 [0.069, 0.217] below the village average. They stop improving at about 800 ticks: they are stuck, not only short of time.

**G4** counts free, perfect sharing, which is the stricter reading. Learners that pay for what they learn stay at 0.58 or below. The strongest rival was first run on 12 seeds, gave 0.756 [0.651, 0.862], and was then extended to 24 because that interval crossed the line. Read the pass with that in mind. Over 20,000 ticks (6 other seeds, last 6,000 ticks scored) it reached 0.652 [0.388, 0.916]: no sign of drifting past the line, but far too wide to prove it. And the pass does not survive a more forgiving food curve: with `width` 30% higher the plain shared net alone reaches 0.814.

## 9. The simple rivals

Every new architecture must beat all of the first group. The second group breaks the physics (one free, perfect memory for all); it shows what remains when sharing costs nothing.

| Rival | Score | |
|---|---|---|
| Fixed rule | 0.061 [0.020, 0.103] | look of the pit -> recipe, optimised over 40 valleys |
| Alone | 0.329 [0.277, 0.381] | remembers, repeats the best, varies a little |
| Copy the richest | 0.511 [0.421, 0.600] | sees the richest person's pot exactly, at no cost; kept here because it is so crude |
| **One-recipe imitator** | 0.518 [0.462, 0.573] | one recipe and one number in the head |
| Tablets only | 0.547 [0.489, 0.605] | |
| Watching and tablets | 0.568 [0.512, 0.624] | |
| **Watching** | 0.584 [0.525, 0.643] | the rival to beat |
| *Shared table of averages* | 0.663 [0.598, 0.727] | |
| *Shared neural net* | 0.722 [0.655, 0.788] | |
| *Larger net ensemble* | 0.742 [0.687, 0.797] | the strongest simple rival so far |

The full watcher beats the one-recipe imitator by only 0.066 [0.020, 0.111]. Three quarters of what a village gains from others is plain imitation. An architecture that beats only the lone learner has shown nothing.

Not rivals but reference points: told the principles without memory of pits, 0.722 [0.651, 0.794]; with a shared memory of pits, 0.935 [0.920, 0.950].

## 10. What was tried and rejected, and the open fault

A part was to be kept only if G1-G3 still held and it did what it was added for.

| Part | Aim | Result | |
|---|---|---|---|
| Distance: a valley 40 ticks across, sight 10 | make skilled people absent, so that tablets matter | tablets add 0.000 [-0.020, 0.021]; learning alone adds only 0.125 [0.069, 0.181], so **G2 fails** | rejected |
| Two hidden constitutions, each other's best food worth half | make "does this apply to me?" matter | being told everyone's constitution adds 0.015 [-0.004, 0.034]; at double strength 0.03 (8 tuning seeds) | rejected |
| Stores that rot instead of a hard cap, children to those with most | make food bind | waste 68% -> 61%, hunger deaths 5% -> 12% (8 equal seeds); the skilled leave no more children | rejected |
| Higher cost of living on top of that | make food bind | see below | rejected |

*Why constitutions did nothing:* people test a copied recipe on themselves, and a few pots settle the matter. Whom to trust matters only where one's own test is slow, dear or unclear.

*The open fault.* Cost of living against the gates, in the version where stores rot (8 tuning seeds; hunger from 6 of them):

| Burn per tick | Gain of learning alone (G2) | Gain from others (G3) | Hunger deaths, watching village |
|---|---|---|---|
| 0.010 | 0.198 | 0.277 | 12% (seeds 6000-6007) |
| 0.015 | 0.127 | 0.305 | 37% |
| 0.020 | 0.055 | 0.250 | 79% |

With 50 fixed places, a land where a lone learner survives leaves a sharing village in surplus. In life surplus becomes more people. The likely cure is therefore room to grow and pits that get crowded, not a better constant.

**Built since, and adopted as a second setting.** [growth.md](growth.md) has 500 places and pits that get crowded. Better cooks then have about 1.5 times as many children, and nothing is wasted. It is for questions about survival, inheritance and children; the setting described here stays the default for questions about knowledge. Its review sets the conditions:

- Count a valley only if its oracle makes at least 2.0 food per tick, and fix that list before any other arm runs. This leaves out about a third of the valleys. The line was chosen after 36 valleys were seen and then held on 8 new ones.
- Report the ratio of sums, the number of people and the food per pot beside the score. A higher score there does not mean that each person knows more.
- Run the rivals `raw` and `slots` too.
- Expect copycats to spread when habits are inherited: a person who never tries anything new has about three times as many children.
- One rule set beforehand (F3, the share of children among newcomers) failed when all valleys are counted.

It lives in `docs/world/growth/` and is not yet part of `kronos_world`.

Left out without a test: Society's limited maker capacity (it made a queueing puzzle: a shared table with no commander reached 0.85), Lean Season's antidotes (no learner with real speech used them), complaints that evade cures (closing pits already make knowledge expire), and a delay between eating and effect.

**Lean Season as a second world.** The review suggests repeating every positive result there. That is right in principle, but not yet possible: 30% more poisonous plants break two gates and 30% fewer let ordinary talk reach 0.84, its learners are handed the true average harm, and its oracle can be beaten. Repair those first.

## 11. Connection to the existing code

**Where it goes.** A new package next to `village_sim` and `kronos_lab`, for example `kronos_world/`: `world.py` (physics, bodies, channels), `eyes.py` (what may be seen), `rivals.py`, `reference.py`. It imports nothing from `village_sim/cognition`.

| From `village_sim` | |
|---|---|
| `rng.py` | reuse. Named streams derived from the seed; one stream per cause (pits, cooking, births, weather), so that arms stay paired |
| `simulation/checkpoint.py` | reuse the approach: whole state saved, only known classes loaded |
| `simulation/fingerprint.py` | same idea, new fields: hash the arrays of the world |
| `simulation/ablation.py` | reuse the paired design and the placebo condition; intervals from `kronos_lab.core.judge` |
| `simulation/run_stats.py` | same rule: observe every tick, draw no random numbers |
| `web/`, `simulation/snapshot.py` | later, if the owner wants to watch the valley |
| `world/`, `simulation/actions/`, needs, the wellbeing score | replaced |
| `simulation/pipeline.py`, `population.py` | replaced by one vectorised `step`; keep the principle that one place adds and removes people |
| Archive and manuscripts | replaced by tablets, which cost work and wear |
| `cognition/` | not carried over. A module returns only as an arm, when it beats the watcher in this world |

The old village stays as it is until the first experiment has passed.

**`kronos_lab`.** Its contract fits as it stands: `run(arm, seed, scale)` returns numbers, claims are frozen, `judge` gives supported, refuted or undecided. Two things to add:

1. *Fresh seeds.* The lab always starts at seed 1000, and CRAFT was tuned while looking at 1000-1019, 1100-1119, 1200-1215, 5000-5025, 6000-6023, 6100-6105, 6200-6205 and 7000-7023. Map lab seeds to valleys with `stable_seed("craft", experiment_key, seed)`.
2. *Rivals by default.* A helper that puts the rivals of section 9 into every experiment, so that none can be forgotten.

**Number of seeds.** Valleys differ a lot: the watcher scores 0.19 in one and 0.80 in another. Paired differences between two different kinds of learner have a standard deviation of 0.11-0.14. With 24 seeds the interval is about +-0.055, with 48 about +-0.04. The lab calls a claim supported only if the whole interval clears the line. So with 24 seeds a claim of "0.05 better" has even odds of being supported when the true gain is about 0.105, and with 48 seeds when it is about 0.09. Plan for 48.

**First engineering steps.** (1) Rewrite `world.py` readably, with a test that the fingerprint equals the prototype's on three seeds. (2) Tests: nothing hidden passes `Eyes`; same seed, same fingerprint in another process; the n-th pit is equal in all arms. (3) Port the rivals and reproduce section 8 within its intervals on new seeds. The prototype's two nets are now seeded; in version 3 they were not, and their runs could not be repeated.

## 12. The first three experiments

Thresholds are proposals. Freeze them in `claims.json` before the full run.

**1. Can the principles be learned without being told their form?** Offline, on recorded pots; no change to the world.
- *Do:* give the pots of `principles.py` to learners that do not know the equations: a net that carries a state from step to step, a net on generic features, a regression with regimes. Let villagers use the result with no memory of pits, as in section 3.
- *Compare with:* the fixed rule, the same fit when told the form, the true principles.
- *Kill:* if at 15,000 village pots the best of them stays below 0.30, or is no better than the same learner given one life's pots. (0.30 is half of what the hint gives above the fixed rule; even with the hint the score is only 0.55.) If it is killed, this world tests memory, not understanding, for minds of this kind, and either the form becomes part of what people are born with, openly, or the hidden process is made simpler.
- *Why first:* everything about principles depends on it.

**2. Do a village's elders pass on principles better than recipes?** The Testament survived in its own world. It hands on what the dead's beliefs have in common. This is its test in a world not built for it.
- *Arms:* the dying leave a belief about treatments; the dying leave their best recipes, in the same count of numbers; the same with shuffled authors; the rivals.
- *Kill:* killed if beliefs do not beat recipes by 0.05 in score, or do not beat watching by 0.05, or if the opening score (`opening`, section 6) does not rise by 0.10 over watching, *with the same share of trial pots in both* (section 6). The library's readers must be allowed to blend elders: that is the control that came closest last time.

**3. What survives a disaster?** At tick 5,000 a plague leaves 5 of 50 people, or all six pits close at once, or both.
- *Arms:* watching; watching and tablets; tablets only; the winner of experiment 2 if there is one.
- *Measure:* food over the next 2,000 ticks against the same village without the disaster.
- *Kill:* if tablets do not shorten the loss by a tenth in any of the three cases, writing has no function here. Remove it rather than weaken watching until it looks useful.
- *Note:* this is the honest version of "absent teachers": a physical event, not a handicap.

Before anyone says that memory, writing or language is *necessary*, retrain or retune the agents without it. Cutting it from agents that were trained with it proves nothing. This is the lesson of the earlier "Scrubber" world, and nobody has done it here.

## 13. Decisions for the owner

1. **Is a world about knowledge, not survival, good enough to start with?** The alternative is to solve the plenty of food first (room to grow, crowded pits). Recommended: start, because experiment 1 needs no survival, and build growth next to it.
2. **Does free, perfect sharing count for G4?** Here it does. With the looser reading the best simple rival is at 0.58, not 0.74.
3. **Leave writing out of the claims** until experiment 3 has shown a use for it. Recommended: yes.
4. **May people be born with the form of the principles** if experiment 1 fails? That is an honest assumption only if it is stated and every rival gets it too.
5. **Keep the old village** frozen for comparison, or retire it once experiment 1 has passed.

*Since then:* 1 is settled, both settings exist. Experiment 1 ended undecided, so 4 is open and matters more than before.

## 14. What is not proven

- That any mind can learn the principles without being told their form. [Tried once](../lab/principles.md): the learner did no better than a book that keeps recipes by pit (+0.013 [-0.011, 0.037] on 96 fresh valleys).
- That a legal channel can carry them. Only free telepathy and plain being told were measured.
- That G4 holds against a cleverer simple learner, or in much longer runs. The pass is narrow, and it is lost when food is 30% more forgiving.
- That results carry over to another world. There is no second world ready.
- That the constants are typical. The design was tuned heavily on seeds 100-107 over three versions. Fresh seeds protect the numbers, not the choice of design.
- Anything about honesty, trade, kinship, territory or conflict. The world has none of them.

## 15. Files

All in `prototype/`, next to this document.

| File | |
|---|---|
| `world.py` | the world, with all rejected parts as switches |
| `agents.py`, `rivals_attack.py`, `sharednet.py` | rivals |
| `told_physics.py` | reference: told the principles |
| `arms.py` | every arm and every stage, with settings |
| `go.py` | runs a stage: `python go.py base "range(6000,6024)" rule,alone,watch final.jsonl` |
| `principles.py`, `opening.py`, `economy.py`, `reg.py` | the other measurements, and the check against version 3 |
| `summary.py`, `final.jsonl`, `long.jsonl`, `opening.jsonl`, `out.log`, `t0.jsonl` | results; `t0.jsonl` holds tuning seeds only |
| `FROZEN.txt`, `frozen.sha256` | what was fixed, and when |

The three original worlds, their logs and the code of the review are in `earlier_worlds.tar.gz`; the review itself is [REVIEW.md](REVIEW.md).

## 16. Repeated on seeds nobody had used

After the design was written, the cheap gates were run again on seeds 9000-9011 with the frozen code. Seed 6000
gave the recorded food to the last digit for random, oracle and watching.

| | Seeds 6000-6023 | Seeds 9000-9011 |
|---|---|---|
| Fixed rule | 0.061 [0.020, 0.103] | 0.123 [0.051, 0.194] |
| Alone | 0.329 [0.277, 0.381] | 0.402 [0.325, 0.479] |
| One-recipe imitator | 0.518 [0.462, 0.573] | 0.574 [0.520, 0.628] |
| Watching | 0.584 [0.525, 0.643] | 0.629 [0.581, 0.677] |
| G2, learning adds | +0.268 [0.225, 0.311] | +0.280 [0.182, 0.377] |
| G3, others add | +0.254 [0.196, 0.313] | +0.227 [0.152, 0.302] |
| Shared neural net | 0.722 [0.655, 0.788] | 0.770 [0.727, 0.814] |
| **G4, larger net ensemble** | 0.742 [0.687, 0.797] | **0.796 [0.755, 0.837]** |
| Told the principles, no memory | 0.722 [0.651, 0.794] | 0.749 [0.682, 0.816] |
| Practical ceiling, `told_pooled` | 0.935 [0.920, 0.950] | 0.944 [0.924, 0.963] |

**G4 is on the line.** On the new seeds the strongest rival passes on the mean by 0.004 and its interval crosses 0.8.
Over all 36 seeds it scores 0.760 [0.721, 0.799]. The room up to the practical ceiling is real and smaller than
first measured: 0.148 [0.110, 0.185] on the new seeds, 0.178 [0.147, 0.209] over all 36. So judge a new
architecture by its paired gain over the strongest rival, not by whether that rival stays under 0.8.
