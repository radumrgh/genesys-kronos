# A layered mind for the new core

> **Status: a design.** No layer of it is built. It rests on three proposals, on the upper limits measured in [layers.md](layers.md),
> and on two small probes made for this document (section 11, tuning valleys only).

## In plain words

**How many layers?** One that exists and at most **four new ones**. One of the four can be built now. The other three wait for the experiment on principles.
If principles cannot be learned, one new layer is left. The three proposals named 22 layers. They were ten different things, and most of those did not earn a place.

**What each one does for a person.** Take Ana. A pit closed this morning and a new one opened. Its root looks wet and pale.

1. **Memory** (exists: today's watcher). *What did I taste, and what did I see others get?* Ana remembers that Ben ate well from the new pit after
   "soak lightly, dry hard". If all other layers fail, she still lives as well as a watcher.
2. **Choice of trials** (new, build now). *Which untried recipe is worth a pot?* Today Ana would change one step at random, and eleven of twelve such changes are no better than
   what she already cooks. With this layer she compares forty changes in her head, by what recipes like these gave before, and cooks none if none looks worth it.
3. **Principles** (new, waits). *How do treatments work here, at any pit?* The dead leave their pots on a shelf. From a hundred of them Ana works out
   that hard drying helps a wet root and ruins a dry one. So she has a good first recipe at a pit nobody has tasted.
4. **Pit sense** (new, waits). *What is this root like inside?* Her first pot is poorer than promised. Only a root tougher than it looks would do that. So she changes her mind
   about every recipe at this pit, not only the one she ate.
5. **Self-doubt** (new, waits). *How far may I trust my own head?* Her last ten promises were too high. She trusts her head less and goes back to Ben's recipe.

**They are not five voices that vote.** All of them write into one number: the food per tick Ana expects from a recipe at a pit. She cooks the highest.

**What we may hope for.** The watcher scores 0.60. Two small probes, on eight tuning valleys, say what is in reach with news a person may legally have:
- *Choice of trials*, fed with the pots the dead left: **0.07 above the watcher**, ahead in all eight valleys, with no hint about how treatments work.
- *Principles* fitted to the same pots, with a hint about their form and with pit sense on top: 0.08 above the watcher on average, but behind it by 0.2 in one valley. That is **no better than the choice of trials** (+0.005 [-0.130, 0.140]).

So a fair hope is 0.65 to 0.70. More needs better principles than our probe got from the shelf. The true ones would give 0.88.

**The weakest point** is therefore layer 3. Its rival is no longer the watcher but layer 2, which is simpler and needs no hint. Layers 4 and 5 stand on layer 3 and fall with it.

**The owner asked for more layers.** In this world more are not worth having. Section 9 says which changes of the world would make them worth something. The two best: ground that people can exhaust together,
and principles that slowly change.

---

## 1. The one formula

For an open pit q and a recipe r a person holds:

- `W`, `Y`: weight and weighted food of what was tasted or seen, as the watcher computes them now (`Learner._evidence`), pits that look alike included;
- `h`: the food the head promises for r at q (layers 3 and 4);
- `k`: how many tasted pots that promise is worth (layer 5), 0 to 10;
- `c`: a correction for promises that keep coming out too high (layer 5), at most 1.

```
expected(q, r) = (Y + k * c * h + 0.2 * 0.06) / (W + k + 0.2)
rate(q, r)     = expected(q, r) / (6 + steps of r)
```

With `k = 0` this is the watcher's own formula, to the last digit. Instinct keeps its present place: a promise worth one pot. So a mind whose upper layers are silent **is** the watcher. That is the main safety of the design.

**One decision**, made when a person is free:

1. Watch somebody? The watcher's rule decides, unchanged: 10% of the time, 50% when young, the best fed of six.
2. Otherwise work out the best recipe at every open pit by the formula. Candidates: instinct's recipe, the five best known recipes at that pit and, when there is a head, 16 small variations of the best one at one pit.
   That pit is the best one seven times in ten, otherwise any.
3. If there is no head, layer 2 may put a trial in place of the best recipe.
4. Cook. When the food comes, tell layers 1, 2, 4 and 5.

## 2. Rules for every layer

**Code.** One class `LayeredMind(PersonalMind)`. Each layer is an object with a stated interface. Settings choose what stands in its place:

| Setting | Layer | Its simple rival, which is what "off" means |
|---|---|---|
| `trials` | `"ranked"` | `"blind"`: the watcher's random variation at the watcher's rate |
| `principles` | `"shelf"` | `"none"`: `k = 0`, no head. Also `"own"`: fitted to one's own pots only |
| `pit_sense` | `"roots"` | `"look"`: the promise uses only the look of the pit and never learns |
| `trust` | `"earned"` | `"fixed"`: `k = 3`, `c = 1` for everybody, always |

"Off" is never a hole. Cutting a layer out would break those above it and make it look necessary.

**Random draws.** `PersonalMind` gets one stream. In `setup` it is split once, always into the same list, whatever is switched on:

```
NAMES = ("memory", "watching", "trials", "principles", "pit", "doubt", "spare1", "spare2")
self.streams = dict(zip(NAMES, self.random.spawn(len(NAMES))))
```

Splitting draws nothing from the parent stream, and a split stream can be saved and loaded (both checked with the numpy in use). A layer draws only from its own stream. `self.random` itself is not used again.
New layers take a spare name, so that old runs stay equal.

- *Test:* switch a layer on but let it return its rival's answer. The fingerprint of the run must not change. Do this for all four settings.
- *Limit:* the valley has one stream for the luck of everybody. From the first different action on, all luck differs. Pits stay the same. Two runs of one arm in one valley differ by a standard deviation of 0.029, and no switch can remove that.

**What a person may know from birth.** Instinct, as every rival has. Form A of layer 3 adds the form of the process (section 5). Any arm that uses it says so in its name, `told_form`, and is also compared with the plainest use of the same hint: the fit with the look of the pit and nothing else.

**What passes between lives** costs no time in the core. This is an addition to the physics. Every claim that uses the shelf must say so, and section 7 has an arm that pays for reading.

## 3. Layer 1: memory (the floor)

| | |
|---|---|
| In | own pots, watched pots, look and number of the open pits |
| Out | `W`, `Y` and the best known recipes for each open pit |
| Rule | `Learner` of `kronos_world/rivals.py`: a watched pot counts 0.6, a pot from another pit at most 0.35 |
| State | about 100 rows of 6 numbers |
| Cost | 0.7 CPU s per 1,000 ticks for the village (measured) |
| Nothing below it | a newborn starts from instinct and watches half the time |
| Rival | the one-recipe imitator (0.52) |
| Kill test | in the finished mind, put the imitator's one recipe in its place. If less than 0.02 is lost, keep the one recipe |

Not to be polished: a perfect memory adds 0.023 in an ordinary stack. **No inherited recipe enters this memory** as long as another layer reads the shelf. In an ordinary stack full weight costs 0.092 and a capped weight brings 0.013.
Without any other new layer the capped form is worth about 0.05, and it is the rival to beat in step 1.

First task: write the watcher as a `PersonalMind`. Its streams differ from the rival's, so the food cannot be equal to the last digit. It must agree within 0.02 on 48 valleys.

## 4. Layer 2: choice of trials

It needs no principles. It is also the tool that all later layers use: "here are some recipes, rank them for this pit".

| | |
|---|---|
| In | the shelf at birth; own and watched pots; the best option of layer 1; the look of the pit |
| Out | "cook this new recipe" or "no trial, cook the best known" |
| State | a ridge regression on 129 features of recipe and look (`features` in `rivals.py`): 129 x 129 + 129 = 16,770 numbers |
| Cost | about 3 CPU s per 1,000 ticks (measured in the probe, not polished) |
| Rival | `"blind"`: a random variation at the watcher's rate |

- *Learning at birth:* solve the regression once over the shelf (section 5 says what lies there). Target: the root of the food. A row resting on n pots has weight n, at most 8. Ridge term 1.
- *Learning later:* one rank-one update per pot. An own pot has weight 1, a watched one 0.5.
- *When:* only where the watcher would make a trial (12% of pots, more when young). The layer can redirect a trial or cancel it. It can never add one.
- *Which:* make 40 variations of the best known recipe at the chosen pit, 40% of them two steps away. For each, the regression gives a mean root m and an uncertainty `u = sqrt(0.12^2 + 0.09 * f' P f)`, where f are its features and P is the inverse matrix.
  Turn m and u into nine possible rates of food per tick. With `best` the rate of the best known recipe:

```
gain  = mean over the nine of max(rate - best, 0)
loss  = max(best - mean rate, 0)
worth = 20 * gain - loss          # 20: pots over which a better recipe pays back
```

  Cook the variation with the highest worth, if that is above 0. Otherwise no trial.
- *Layers below ignorant:* a newborn without own pots starts from instinct's recipe. While the shelf holds fewer than 1,000 pots, trials are blind. This line was not in the probe. It is there because with own pots only the rule gained nothing (-0.030 [-0.083, 0.023]).
- *With layer 3 present:* the head already ranks untried recipes, and separate trials then cost food (0.026). So layer 2 is switched off at step 2 and gets a second chance at step 6.

**Both parts are needed.** The shelf without the right to cancel gave -0.008. The right to cancel without the shelf gave -0.030. Together they gave +0.069 [0.025, 0.114].
The settings (20, 0.12, 40) are first guesses. Tune the 20 over 10, 20, 40 and nothing else.

**Kill test**, 96 fresh valleys, because these runs take under a minute:
1. At least 0.04 over the watcher, lower end above 0. At this step the watcher *is* this mind with blind trials.
2. Over the watcher who reads the same shelf into its memory (at most ten pots' weight per recipe, ten recipes per closed pit): the lower end above 0. This is the strongest legal rival. In the probe layer 2 led it by 0.034 [-0.070, 0.137], so this test is open.
   If layer 2 has no clear lead, keep the one with the higher mean and do not call layer 2 a layer that has earned its place.
3. The shelf of another valley must bring at least 0.03 less.
4. A sign that it works for the right reason: at least 13 trials in 100 truly beat the usual recipe (measured from outside, with the hidden facts). Blind trials reach 8. A hint that is true in one trial of four reaches 13 and brings 0.074.

The most it can bring is 0.207.

## 5. Layer 3: principles, from the shelf of the dead

Principles and passing them on are one layer. One person's own pots give principles no better than watching (0.534 against 0.600). They begin to pay somewhere between 1,500 and 5,000 pots. A person eats about 130.

**The arithmetic that makes it possible.** In the probe a dead person left on average 131 own pots, at 5 or 6 pits, in only 40 different combinations of pit and recipe. After 1,500 ticks the dead had left about 5,200 pots.
The last 100 dead hold about 13,000. So nobody has to wait for generations to add up: one shelf holds enough. A line of parents and children would not do it. Eight lives in a row are about 1,000 pots.

| | |
|---|---|
| In | at birth: the shelf |
| Out | a head: `promise(look, recipes)`, `roots(look, n)`, `cook(roots, recipes)` |
| When | **once, at birth.** One's own pots are 1% of the shelf, so a nightly "sleep" is not in this design |
| State | form A: 78 numbers. Form B: the weights of a small net |
| Cost | form A: 150 steps of 0.4 to 0.8 ms (measured on a busy machine), 44 births per 1,000 ticks: 3 to 5 CPU s |
| Layers below still ignorant | with fewer than 3,000 pots on the shelf there is no head and `k = 0`. The first people are watchers |

**What is left at death** (`testament`). Own pots only, never watched ones, so that no pot is counted twice. One row per pit and recipe: pit, recipe number, count, mean food. One row per pit: pit, two numbers of its look.
At most 60 rows and 12 pits, the most used first: `testament_size = 60 * 4 + 12 * 3 = 276`. About 180 were used on average. `testament_places = 100`. Forty places scored a little less in the probe (0.602 against 0.641) and are the first saving to try.
It holds no recipe marked as good, and no advice.

**Form A: told the form.** As the fitter in `prototype/principles.py`, cut down.
- Unknown: B, B2, G, H (78 numbers), and the condition of each pit on the shelf (4 numbers each, thrown away afterwards).
- Loss: squared error of the root of the food, weight `1 / (0.12^2 / n + 0.05^2)` for a row with n pots, plus the distance to what is common to all valleys (spread 0.84 for B, B2, G and 0.6 for H), plus the distance of each pit's condition to what its look suggests.
- 150 Adam steps on 300 random rows each, rate 0.05 falling to 0.003 along a cosine, started from what is common to all valleys.
- The gradient is written by hand in numpy. It equals that of torch and is four to seven times faster. With torch the cost would be about 20 s per 1,000 ticks.
- **What is told:** the equation with its sharpness and width, the usual condition of a raw root and how much roots, looks and pots vary. All of it is more than any rival has.

**Form B: not told the form.** The winner of the experiment on principles behind the same three calls. The shelf stays as it is, because pots mean the same to every learner. Nets are **never** averaged or added between people.
If the winner carries a state from step to step, `roots` are guesses about its first state. If it has no state, there is no layer 4 (section 6).

**A start from the parent** (`gift`, 78 numbers) is a separate small step, off at first. On the pots of a watching village it brought nothing (+0.003 [-0.040, 0.046]). It may matter once people cook only what they already know to be good:
there it brought +0.072 [-0.063, 0.206] in one round and +0.009 [-0.090, 0.108] in the next. The gift is a starting point for the fit, never evidence.

**The rival is layer 2 with the same shelf**, or whatever won step 1. The watcher is no longer enough. On the eight tuning valleys the two were level, and even principles from 15,000 free pots led by only 0.053 [-0.098, 0.204].

**Kill tests**, 48 fresh valleys:
1. At least 0.05 in score over that rival, lower end of the interval above 0.
2. Opening score (first 100 pots at new pits) at least 0.10 over watching. Otherwise it may be useful, but it is not principles.
3. The shelf of another valley must bring nothing. Its gain must be at least 0.05 smaller.
4. The same count of numbers spent on the dead's best recipes must do worse by 0.05.
5. Over 20,000 ticks (12 valleys) the opening score of the last third must not fall more than 0.03 below that of the middle third. People with good principles cook few different things, so their pots may teach less.
   In the probe two such rounds did not lower the score on average (+0.011 [-0.115, 0.137]), but one valley of eight fell by 0.3.

## 6. Layer 4: pit sense, and layer 5: self-doubt

**Pit sense**

| | |
|---|---|
| In | the look of a pit, own and watched pots there, the head |
| Out | `h` for every recipe at that pit, tasted or not |
| State | for each of 6 open pits: 100 imagined roots of 4 numbers, 100 weights, and the food of about 30 recipes on each root |
| When | after every own or watched pot. Thrown away when the pit closes |
| Cost | about 10 CPU s per 1,000 ticks (estimate, section 8). The dearest layer |

- *Start:* 100 roots that fit the look: the usual root, corrected by the look, with the known spread and the batch noise added.
- *Update:* for a pot with recipe r and food y, `log weight = 0.995 * log weight - (log y - log cook(root, r))^2 / (2 s^2)`, with `s^2 = 0.15^2 + 0.2^2` for an own pot, plus `0.45^2` for a watched one. The 0.15 stands for principles that are not quite right.
- *Promise:* `h(q, r)` is the weighted mean food over the roots. A recipe that is good only if the guess is exact therefore loses to a forgiving one.
- *Layers below ignorant:* without a head there are no roots and the layer returns nothing. With a poor head it bends the roots to excuse the head's errors. Layer 5 has to catch that.
- *Rival:* `"look"`. The roots keep equal weights. What was tasted still corrects each recipe by itself through `W` and `Y`.
- *Kill test:* less than 0.03 over that rival, or the interval touches 0. Expected 0.05 to 0.08: the ordinary form earned 0.077 with principles from 15,000 pots.
- *Form B without a state:* dropped. The rival does the job.

The ceiling study used 200 roots. Check on tuning valleys that 100 lose less than 0.01; otherwise pay for 200.

**Self-doubt**

| | |
|---|---|
| In | before each own pot: the promise `h` for what is cooked. After it: the food y |
| Out | `k` and `c`, for two classes: recipes already tasted at this pit, and recipes new to it |
| State | 6 numbers: mean error, squared error and count for each class |
| Cost | nothing worth counting |

- *Update:* `e = log y - log h`. Mean and square of `e` run over about the last 30 own pots of the class.
- *Trust:* `v` = variance of `e` minus 0.0625 (luck and batch), at least 0.02. Then `k = 0.0625 / v`, at most 10. A flawless record gives about 3, the fixed value used in the ceiling study.
- *Correction:* `c = exp(mean error)` between 0.14 and 1. Of many new recipes the head picks the one it is most wrong about in the hopeful direction. This correction is made for that.
- *Way back:* when `k` for new recipes is near 0, none is cooked and no evidence comes. So with every own pot the record of a class that was not used moves 1% back to its start.
- *Layers below ignorant:* a newborn starts at `k = 3`, as if that rested on ten pots. Without a head `k = 0`.
- *Rival:* `"fixed"`. Second rival: follow whichever of memory and head ate better over the last 20 pots.

*Kill test, fixed beforehand and different from the others, because this layer is an insurance:*
1. Make the principles 60% wrong on purpose. (`bent` in `layers/mind.py` does it.) It must win back at least 0.15 over fixed trust. The perfect version wins back 0.295 there.
2. With the principles people really have, it may not cost more than 0.01.
3. It is **called a layer** only if removing it costs 0.02 in ordinary valleys. Its upper limit there was 0.028 with principles from 15,000 pots, so it may well fail. Then it stays as a safety device and is not counted.

The case for it is real: in valley 107 principles from the shelf scored 0.46 where the watcher scores 0.68, and even 15,000 free pots gave only 0.46.

## 7. Order of building

One step at a time. A step is accepted against the mind of the step before, on paired valleys. If it fails, it is taken out before the next begins.

| Step | What | Needs | Accepted if |
|---|---|---|---|
| 0 | `LayeredMind` with everything off | the core | within 0.02 of the rival `watch`; the test of random draws passes |
| 1 | the shelf, and layer 2. In the same run: the watcher with the shelf | step 0 | kill test of section 4 |
| **Gate** | **result of the experiment on principles** | | section 10 |
| 2 | layer 3, with `pit_sense="look"`, `trust="fixed"` | gate | tests 1 to 4 of section 5 |
| 3 | layer 4 | step 2 | kill test above |
| 4 | layer 5 | step 3 | kill test above |
| 5 | a start from the parent | step 2 | 0.02 |
| 6 | all together on new valleys: each layer off once, layers 3, 4 and 5 off as a group, layer 2 on again | all | a layer whose removal costs less than 0.02 goes, the least useful first. Then repeat |
| 7 | robustness: 20,000 ticks; reading costs one tick per testament (the newborn rests that long); 40 places | step 6 | reported, not a gate |

*Step 2 will probably fail test 1 alone.* The probe had pit sense and was only level. So if step 2 falls short but its interval reaches 0.05, steps 3 and 4 are built once on top and the group is judged by test 1. This is the only second chance,
and each of the three must still pass its own test against its own rival. If the group fails, layers 3, 4 and 5 all go and the mind of step 1 stays.

*Step 6 has one more idea to test.* Layers 2 and 3 failed in different valleys: principles lost by 0.29 in valley 107 and won by 0.22 in valley 105. Let the regression give a second promise in the formula, with its own `k` and `c` from layer 5.
Always following the better of the two would bring 0.07 over layer 2. That is with hindsight, so it is an upper limit. It would also give self-doubt a real job.

**Seeds.** Tuning on 100-107 only. Each step gets its own 48 valleys (96 for step 1): `stable_seed("craft", "mind/<step>", n)`. Rule and settings are committed before the run. After switching a layer off, trust and trial rate are tuned again with the same effort.

**What 48 valleys can show**, one run each, from the spread in the ceiling study:

| Comparison | Half-width of the interval |
|---|---|
| layer 2 against the watcher or blind trials | 0.017 to 0.025 (0.012 to 0.018 with 96) |
| layer 2 against the watcher with the shelf | 0.036 (0.025 with 96) |
| principles against layer 2 | 0.047 |
| pit sense against the look | 0.017 |
| self-doubt, ordinary valleys | 0.009 |
| self-doubt, principles 60% wrong | 0.059 |

"Accepted" always means: the mean reaches the line **and** the lower end is above 0. It does not mean that the whole interval clears the line. A claim for the lab needs its own frozen experiment.

**The strongest rival of all**, three nets on a free perfect memory of the whole village, scores 0.74 to 0.80. It breaks the physics, so it is no gate. It is printed next to every result, and this mind may well stay below it.

## 8. Size and cost

| Part | Numbers per person | CPU s per 1,000 ticks, village |
|---|---|---|
| World | | 0.3 (measured) |
| 1 Memory and watching | about 600 | 0.7 (measured) |
| 2 Choice of trials | 17,000 | 3 (measured, in the unpolished probe). Not needed once there is a head |
| 3 Principles | 78 | 3 to 5 (timed step) |
| 4 Pit sense: news | 21,000 | 2 (timed parts) |
| 4 Pit sense: 16 variations and about 36 known recipes per decision | | 8 (timed parts) |
| 5 Self-doubt | 6 | 0 |
| Shelf, shared | 27,600 at most | |
| **Together** | | **about 15; limit 30** |

These are sums of parts, not a timed mind. Step 3 must time it. If it exceeds 20, cut in this order: 60 roots, 8 variations, think a pit over only after news or one time in five.
At 15 s a run of 10,000 ticks takes 150 s, so one comparison on 48 valleys costs four CPU hours. Try eight tuning valleys first.

## 9. What was dropped, and what would bring it back

| Dropped | Why | What change in the world would make it worth something |
|---|---|---|
| Imagination, a stronger search | +0.001 [-0.008, 0.009] when perfect. Small variations ranked by the same head do as well | Longer recipes, for example 8 steps. Then small changes get stuck. With *true* principles a book of recipes already beats variations by 0.036 |
| Experiments for the village, curiosity | 2,000 free extra pots: -0.013 [-0.042, 0.016] | **Principles that slowly change**, for example every 3,000 ticks. Then old pots mislead and somebody has to test again |
| Whom to watch, reading others | +0.005 [-0.006, 0.015] once there is a head | Tests that are slow, dear or unclear, such as an illness that comes days later. Or people who gain by misleading others |
| Inherited recipes | +0.013 [-0.010, 0.035]; harmful with full weight | Pits that come back, as with seasons. Or a plague that takes the teachers: where nobody watches they are worth 0.194 |
| A better memory | +0.023 when perfect | Pits that come back |
| Sleep, refitting during life | own pots are 1% of the shelf. Not measured | Principles that change within a life |
| A testament of beliefs (156 numbers) | saves nothing: a will of pots has about 180. Sums of beliefs also assume that all the dead made the same small error. It stays a rival in the experiment on testaments | A shelf with little room, or pots by the thousand per life |
| How long to think; habit | thinking costs no ticks here, so nothing can be saved | Thought that costs time |
| Noticing that a pit closed | everybody sees it | |
| Pricing all actions against each other | the watcher's fixed shares of time are the rival, and nothing measured speaks against them | Ground that is exhausted: see below |

**Which change first?** By the evidence so far:

1. **Ground that people can exhaust together.** This is being built (`work/growth`). There the oracle, which does what is best for one person, is not the best a village can do. One that spares tired ground made 1.2 times as much
   ([1.005, 1.405], tuning valleys). So there is room of about 0.2 for looking ahead, for expecting where others will dig, and for agreeing. None of these layers can earn anything in today's valley.
2. **Principles that slowly change.** This gives work to four things that have none today: noticing change, forgetting, experiments, and doubt about what the dead left. It breaks the promise of DESIGN.md that principles last for ever, so it must be a switch, off by default.

For either change do first what was done here: build the perfect version of the layer and measure it. Below 0.03 nothing is built. In today's world we would not add a sixth layer.

## 10. What waits for the experiment on principles

Layers 3, 4 and 5 wait. Layers 1 and 2 and the shelf do not. The experiment hands each learner 15,000 pots and lets villagers use the result with the look of the pit only.

| It finds | Then |
|---|---|
| a learner told nothing, not prepared elsewhere, that scores at least 0.40 | form B, layers 3 to 5 |
| only one prepared on other valleys does | form B under its own name. Layer 2 and the rivals get the same preparation |
| only the fitter told the form does | **the owner decides** (DESIGN.md, section 13, question 4). If yes: form A, called `told_form`, and the answer to "can principles be learned?" stays no |
| none, or the owner says no | layers 3, 4 and 5 are not built |

*Why 0.40, when the experiment itself asks for 0.30?* The fitter told the form gives both numbers, on different valleys. Principles that score 0.26 with the look only give 0.55 in a full mind, below the watcher. Principles that score 0.55 give 0.79.
In between, 0.05 over the watcher needs about 0.4. This is a straight line through two points, so check it: put the winner's result into the ordinary stack (`layers/mind.py`, `head=`; form B needs an adapter) on eight tuning valleys before building anything.
The winner must also reach this with about 13,000 pots from the shelf and with a fit that costs less than 0.2 s at birth. A run has about 440 births, so a fit of minutes is of no use.

**If they are not built**, what takes their place:
- for principles: the ranker of layer 2;
- for pit sense: averages of what was tasted, as today;
- for self-doubt: the share of one's own trials that beat the usual recipe. If it stays under 5% over 20 trials, trials are halved. This is a line of code, not a layer.

That mind has one new layer, and we would say so. It is no consolation prize: in the probe it did as well as principles with the hint.

## 11. The two probes

Eight tuning valleys (100-107), so they guide the design and prove nothing. Code, raw results and the script for the tables are in [mind/](mind/).

**Can a shelf carry principles?** A watching village runs; each dead person leaves their own pots; a person born at tick 3,600 fits form A to the shelf. The result is judged in the ordinary stack of the ceiling study.
Pit sense is the ordinary one, trust is fixed, and everybody has the same principles. The fit is therefore legal in what it reads, but the village is not yet one of private minds.

| Arm | Score | Over the watcher |
|---|---|---|
| Watcher | 0.558 | |
| Principles from one person's own pots | 0.516 | -0.042 [-0.182, 0.099] |
| **Shelf of the last 100 dead, one short fit** | **0.641** | **+0.083 [-0.034, 0.200]** |
| Shelf of the last 40 dead, one short fit | 0.602 | +0.044 [-0.138, 0.226] |
| Shelf of 100, four generations, each starting from its parent | 0.644 | +0.086 [-0.033, 0.205] |
| The same, one round later, on the pots of people who hold these principles | 0.634 | +0.076 [-0.032, 0.185] |
| The same, two rounds later | 0.655 | +0.097 [-0.042, 0.236] |
| The first 15,000 pots of the village, free, long fit | 0.689 | +0.131 [-0.011, 0.273] |

What it says:
- The shelf keeps about two thirds of what 15,000 free pots give, with 150 steps instead of 2,800. If it holds, a channel between lives can carry principles in this world.
- It may not hold: the interval includes 0. Valleys differ very much: principles win by 0.25 in valley 103 and lose by 0.22 in valley 107.
- The later rounds are villages that already hold principles, so their pots are less varied. There was no clear loss.

**Can trials be chosen without principles?**

The frozen prototype in Python. Every arm watches like the watcher. No arm is told anything about the form.

| Arm | Score | Over the watcher |
|---|---|---|
| Watcher | 0.567 | |
| Regression on own news picks the trial | 0.590 | +0.024 [-0.031, 0.078] |
| The same, and may cancel it | 0.537 | -0.030 [-0.083, 0.023] |
| Watcher who reads the shelf into its memory, capped | 0.603 | +0.036 [-0.048, 0.120] |
| Regression with the shelf picks the trial | 0.559 | -0.008 [-0.098, 0.082] |
| **The same, and may cancel it** (layer 2) | **0.636** | **+0.069 [0.025, 0.114]** |

- Layer 2 is ahead in eight of eight valleys (0.02 to 0.18). It is the best of five variants tried, so expect less on fresh valleys.
- The gain of the watcher with the shelf comes from a single valley (0.28 in 102).
- The two probes use different engines (compiled and Python). Their watchers differ by -0.008 [-0.058, 0.041], so comparing across them is rough.
- In both, the dead person's will is read at no cost in time.

To run them, work on copies:

    cp -r docs/world/prototype /tmp/probe && cp docs/world/layers/*.py docs/world/layers/fast.c docs/world/layers/settings.json docs/world/mind/* /tmp/probe
    cd /tmp/probe && export OMP_NUM_THREADS=1
    python probe_table.py                    # the tables above, from the recorded runs
    python grad.py                           # the gradient against torch, and its time
    python shelf.py "[100]"                  # prints one line per valley, about 3 CPU minutes each
    python rank.py "[108]"                   # adds to rank.jsonl, about 3 CPU minutes per valley

## 12. What is not known

- Whether principles can be learned without being told their form. All numbers on principles used that hint.
- Whether private minds do as well as the shared principles of the probe. Fifty people with slightly different errors may do better, because they do not all make the same mistake, or worse.
- Whether the settings are right. Trust, trial rate and number of roots were chosen on eight valleys at most.
- Whether principles from a shelf can beat a plain regression on the same shelf at all. This is now the central test.
- Whether the gains add up. Principles and pit sense did in the ceiling study. Principles and choice of trials did not: they replace each other. **So the finished mind will probably have one new layer or three, not four.**
- Whether anything here carries over to another world.
