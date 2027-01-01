# A layered mind for the new core

> **Status: a design.** No layer of it is built. It rests on three proposals, on the upper limits measured in [layers.md](layers.md),
> and on two small probes made for this document (section 11, tuning valleys only).
> **It was then attacked by somebody else, with fresh valleys (section 13).** Layer 2 did not survive as designed. What was changed is marked by its reason; what stays doubtful is at the end.

> **Decision after the experiment on principles: layers 3, 4 and 5 are not built.** Section 10 set the condition before the result. The learner that is told nothing
> led the book of average recipes by 0.061 in the author's run, but by only 0.029 [0.003, 0.055] on 96 fresh valleys, where 0.05 was asked. It led a book that keeps recipes by pit by 0.013 [-0.011, 0.037].
> With layer 2 already failed, **no new layer has earned a place in today's valley**. Open: whether people may be born with the *form* of the principles. Told the form, a careful
> planner leads that second book by 0.049 [0.021, 0.077], without any pit sense.

## In plain words

**How many layers?** One that exists and at most **three new ones at a time**. None of them is ready to be built. Below they have the numbers 2 to 5, but 2 and 3 are **one layer with two possible engines**: both learn from the pots of the dead what a
recipe will give, both rank untried recipes, and 2 is switched off when 3 is on. So the count is: memory, a model of food, pit sense, self-doubt.
If principles cannot be learned, **no** new layer has shown its worth so far. The three proposals named 22 layers. They were ten different things, and most of those did not earn a place.

**What each one does for a person.** Take Ana. A pit closed this morning and a new one opened. Its root looks wet and pale.

1. **Memory** (exists: today's watcher). *What did I taste, and what did I see others get?* Ana remembers that Ben ate well from the new pit after
   "soak lightly, dry hard". If all other layers fail, she still lives as well as a watcher.
2. **Choice of trials** (new; failed its first fair test, see below). *Which untried recipe is worth a pot?* Today Ana would change one step at random, and eleven of twelve such changes are no better than
   what she already cooks. With this layer she compares forty changes in her head, by what recipes like these gave before, and cooks none if none looks worth it.
3. **Principles** (new, waits). *How do treatments work here, at any pit?* The dead leave their pots on a shelf. From a hundred of them Ana works out
   that hard drying helps a wet root and ruins a dry one. So she has a good first recipe at a pit nobody has tasted.
4. **Pit sense** (new, waits). *What is this root like inside?* Her first pot is poorer than promised. Only a root tougher than it looks would do that. So she changes her mind
   about every recipe at this pit, not only the one she ate.
5. **Self-doubt** (new, waits). *How far may I trust my own head?* Her last ten promises were too high. She trusts her head less and goes back to Ben's recipe.

**They are not five voices that vote.** All of them write into one number: the food per tick Ana expects from a recipe at a pit. She cooks the highest.

**What we may hope for.** The watcher scores 0.59 to 0.60. The first finding of the attack is that **it tries new recipes too often**. With a third of its trials, and nothing else changed, it scores 0.63. That is one number in a settings file, not a layer, and it is now the rival to beat.
- *Choice of trials*, fed with the pots the dead left: 0.07 above the watcher in the probe on eight tuning valleys, **0.031 [0.004, 0.058] on 24 fresh ones**. Against the watcher with a third of the trials, at the same rate, **0.007 [-0.020, 0.035]**. It makes frequent trials less wasteful, and simply making fewer of them does the same or better.
- *Principles* fitted to the same pots, with a hint about their form and with pit sense on top: 0.08 above the watcher on eight tuning valleys, but behind it by 0.2 in one. Not yet tried on fresh valleys with a legal shelf.
- *What the upper limits say on 24 fresh valleys:* principles from 15,000 free pots, with the hint and with pit sense, lead the watcher with a third of the trials by 0.111 [0.075, 0.147]. **Without pit sense they lead it by 0.009 [-0.036, 0.055], which is nothing.**
  So layers 3 and 4 are worth something only as a pair, and are built and judged as a pair.

So nothing measured on fresh valleys shows that a legal mind beats 0.64. The room is there: true principles would give 0.88, and perfect trials 0.8. It is a hope, not a forecast.

**The weakest point** is layer 3. Everything new now hangs on it: layers 4 and 5 stand on it and fall with it, and layer 2 is no safety net.

**The owner asked for more layers.** In this world more are not worth having. Section 9 says which changes of the world would make them worth something. The two best: ground that people can exhaust together,
and principles that slowly change.

---

## 1. The one formula

For an open pit q and a recipe r a person holds:

- `W`, `Y`: weight and weighted food of what was tasted or seen, as the watcher computes them now (`Learner._evidence`), pits that look alike included;
- `h`: the food the head promises for r at q (layers 3 and 4);
- `k`: how many tasted pots that promise is worth (layer 5), 0 to about 3;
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
| `trials` | `"ranked"` | `"blind"`: the watcher's random variation, **at a third of the watcher's rate** (0.04 and 0.17 in place of 0.12 and 0.5) |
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

- *Test:* switch a layer on but let it return its rival's answer. The fingerprint of the run must not change. Do this for all four settings. The rival's draws come first and the layer's own draws from a child of the same stream
  (`self.streams[name].spawn(1)`). With one shared stream the ranked trial would use up draws, and the test would fail for a reason that has nothing to do with the layer.
- *Limit:* the valley has one stream for the luck of everybody. From the first different action on, all luck differs. Pits stay the same. Two runs of one arm in one valley differ by a standard deviation of 0.029, and no switch can remove that.

**What a person may know from birth.** Instinct, as every rival has. Form A of layer 3 adds the form of the process **and what every treatment does on average over all valleys** (section 5). Any arm that uses it says so in its name, `told_form_and_averages`, and is also compared with the plainest use of the same hint: the fit with the look of the pit and nothing else.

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
In the ceiling study the capped form was worth 0.05 to a plain watcher, but there it held every pot of the village, the living included. From the legal shelf it is worth 0.013 [-0.001, 0.027], and 0.008 [-0.013, 0.030] when trials are a third (24 fresh valleys).

First task: write the watcher as a `PersonalMind`. Its streams differ from the rival's, so the food cannot be equal to the last digit. It must agree within 0.02 on 48 valleys.

## 4. Layer 2: choice of trials

> **Do not build it as it stands.** On fresh valleys it brought 0.031 over the watcher, below its own line of 0.04, and 0.007 [-0.020, 0.035] over a watcher that merely tries as seldom. What follows is kept as the description of what was tested,
> and because a better chooser still has much to win (last paragraph).

It needs no principles. It is also the tool that all later layers use: "here are some recipes, rank them for this pit".

| | |
|---|---|
| In | the shelf at birth; own and watched pots; the best option of layer 1; the look of the pit |
| Out | "cook this new recipe" or "no trial, cook the best known" |
| State | a ridge regression on 129 features of recipe and look (`features` in `rivals.py`): 129 x 129 + 129 = 16,770 numbers |
| Cost | about 3 CPU s per 1,000 ticks (measured in the probe, not polished) |
| Rival | `"blind"`: a random variation at a third of the watcher's rate |

- *Learning at birth:* solve the regression once over the shelf (section 5 says what lies there). Target: the root of the food. A row resting on n pots has weight n, at most 8. Ridge term 1.
- *Learning later:* one rank-one update per pot. An own pot has weight 1, a watched one 0.5.
- *When:* only where the watcher would make a trial (23% of all pots, measured: 12% for the old, far more for the young). The layer can redirect a trial or cancel it. It can never add one.
- *Which:* make 40 variations of the best known recipe at the chosen pit, 40% of them two steps away. For each, the regression gives a mean root m and an uncertainty `u = sqrt(0.12^2 + 0.09 * f' P f)`, where f are its features and P is the inverse matrix.
  Turn m and u into nine possible rates of food per tick. With `best` the rate of the best known recipe:

```
gain  = mean over the nine of max(rate - best, 0)
loss  = max(best - mean rate, 0)
worth = 20 * gain - loss          # 20: pots over which a better recipe pays back
```

  Cook the variation with the highest worth, if that is above 0. Otherwise no trial.
- *Layers below ignorant:* a newborn without own pots starts from instinct's recipe. While the shelf holds fewer than 1,000 pots, trials are blind. This line was not in the probe. It is there because with own pots only the rule gained nothing (-0.030 [-0.083, 0.023]).
- *With layer 3 present:* the head already ranks untried recipes, and separate trials then cost food (0.026). So layer 2 is off when layer 3 is on. They are two engines for one place.

**What the probe said:** the shelf without the right to cancel gave -0.008, the right to cancel without the shelf -0.030, together +0.069 [0.025, 0.114]. This was the best of five variants on eight tuning valleys. On fresh valleys less than half of it was left.
The settings (20, 0.12, 40) are first guesses. Tune the 20 over 10, 20, 40 and nothing else.

**Kill test** for this or any other chooser, 96 fresh valleys, because these runs take under a minute:
1. At least 0.04 over the watcher **with a third of the trials**, lower end above 0. The chooser may have its own rate, tuned with the same effort.
2. Over that same watcher when it also reads the shelf into its memory (at most ten pots' weight per recipe, ten recipes per closed pit): the lower end above 0. On 24 fresh valleys this rival scored 0.640, the layer 0.619, and the layer at the lower rate 0.639.
   If the layer has no clear lead, keep the simpler one and do not call it a layer.
3. The shelf of another valley must bring at least 0.03 less.
4. *Reported, not a test:* how many of its cooked trials truly beat the usual recipe (measured from outside, with the hidden facts). Blind trials reach 8 in 100, and a hint that is true in one trial of four reaches 13.
   It cannot be a test, because a layer that may cancel can raise this share by cooking almost nothing.

**The most it can bring is about 0.23, not 0.207.** The 0.207 of the ceiling study belongs to the best of 20 variations, all one step away. This layer looks at 40, and 40% of them are two steps away. The perfect version of *that* brings
0.230 [0.206, 0.254] over the watcher on 48 fresh valleys and beats the old one there by 0.032. Added to a watcher who reads every pot of the village and makes a third of the trials it still brings 0.172 [0.136, 0.207].
So the room is real, and the ridge regression does not reach it. It cooked 89% of the trials offered to it: it hardly ever said no.

## 5. Layer 3: principles, from the shelf of the dead

Principles and passing them on are one layer. One person's own pots give principles no better than watching (0.534 against 0.600). They begin to beat the *watcher* somewhere between 1,500 and 5,000 pots.
**Against a watcher with a third of the trials that is not enough:** principles from 5,000 pots lead it by 0.056 [-0.012, 0.124], those from 15,000 by 0.155 [0.101, 0.209] (valleys 14000-14023). If that watcher too reads every pot of the village, as the
fitter of the 15,000 pots does, the leads are 0.002 [-0.065, 0.070] and 0.101 [0.069, 0.133]. A person eats about 130.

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
- **What is told:** the equation with its sharpness and width; **what each treatment does on average over all valleys (78 numbers) and how much valleys differ from that**; the usual condition of a raw root; how much roots, looks and pots vary.
  All of it is more than any rival has. On their own the averages are of little use: a head that knows only them scores 0.197 on valleys 100-107, where the watcher has 0.558. How much worse the fit would be without them was not measured.

**Form B: not told the form.** The winner of the experiment on principles behind the same three calls. The shelf stays as it is, because pots mean the same to every learner. Nets are **never** averaged or added between people.
**Without a state, form B is layer 2 with another regression.** Both turn (recipe, look) into food, are fitted to the same pots and rank the same candidates. The learner that led the experiment's tuning is a likeness measure on the very counts that layer 2 uses. So form B
must beat the ridge regression in the same place, or the simpler one is kept. Its fit is cheap: a shelf of 100 has some 900 distinct rows (three valleys), well under 0.1 s.
If the winner carries a state from step to step, `roots` are guesses about its first state. If it has no state, there is no layer 4 (section 6).

**A start from the parent** (`gift`, 78 numbers) is a separate small step, off at first. On the pots of a watching village it brought nothing (+0.003 [-0.040, 0.046]). It may matter once people cook only what they already know to be good:
there it brought +0.072 [-0.063, 0.206] in one round and +0.009 [-0.090, 0.108] in the next. The gift is a starting point for the fit, never evidence.

**The rival is the winner of step 1**: today the watcher with a third of the trials, with the shelf in its memory (0.640). The watcher as it was is no longer enough. On the eight tuning valleys principles from the shelf, with pit sense, led the watcher with a third of the trials
by 0.081 [0.005, 0.157], and were level with the same watcher when it reads all pots of the village (+0.001 [-0.105, 0.106]) and with layer 2. Even principles from 15,000 free pots led by only about 0.05.

**Kill tests**, 48 fresh valleys, **for layers 3 and 4 together**:
1. At least 0.05 in score over that rival, lower end of the interval above 0.
2. Opening score (first 100 pots at new pits, at an equal share of trial pots: see DESIGN.md section 6) at least 0.10 over **the rival of test 1**, which has the same shelf. Over watching alone would not do: old recipes from a shelf help at new pits too. Otherwise it may be useful, but it is not principles.
3. *Reported, not a test:* the shelf of another valley. A head from a wrong valley scores 0.067 where the watcher has 0.558 (perfect principles of another valley in the ordinary stack, valleys 100-107), so this comparison passes whatever the layer does.
   It shows that the numbers come from the shelf, and nothing more. The arm needs the other shelf as a setting, because the hooks of the core only show this valley's.
4. The same count of numbers spent on the dead's best recipes must do worse by 0.05.
5. Over 20,000 ticks (12 valleys), at an equal share of trial pots, the opening score of the last third must not fall more than 0.03 below that of the middle third. People with good principles cook few different things, so their pots may teach less.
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
- *Kill test:* less than 0.03 over that rival, or the interval touches 0. Expected 0.05 to 0.10: with principles from 15,000 pots the ordinary form earned 0.077 [0.053, 0.100] in the ceiling study and 0.102 [0.070, 0.133] on 24 fresh valleys.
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
- *Trust:* `v` = variance of `e` minus 0.0625 (luck and batch), at least 0.02. Then `k = 0.0625 / v`. Because of the floor of 0.02 it lies between 0 and 3.1, and a flawless record gives about the fixed value of the ceiling study.
  So this layer can only take trust away, never give more than its rival. (An earlier text said "at most 10", which could never happen.)
- *Correction:* `c = exp(mean error)` between 0.14 and 1. Of many new recipes the head picks the one it is most wrong about in the hopeful direction. This correction is made for that.
- *Way back:* when `k` for new recipes is near 0, none is cooked and no evidence comes. So with every own pot the record of a class that was not used moves 1% back to its start.
- *Layers below ignorant:* a newborn starts at `k = 3`, as if that rested on ten pots. Without a head `k = 0`.
- *Rival:* `"fixed"`. Second rival: follow whichever of memory and head ate better over the last 20 pots.

*Kill test, fixed beforehand and different from the others, because this layer is an insurance:*
1. Make the principles 60% wrong on purpose. (`bent` in `layers/mind.py` does it. The mind needs a setting that takes a given head, made outside from the hidden facts, for this test only.) It must win back at least 0.15 over fixed trust. The perfect version wins back 0.295 there.
   **It must also not score below the second rival**, which follows whichever of memory and head ate better. Fixed trust scores 0.325 there and a mind without any head 0.600, so *anything* that switches a bad head off passes the first half.
2. With the principles people really have, the lower end of the interval of (with it - fixed trust) must be above -0.01.
3. It is **called a layer** only if removing it costs 0.02 in ordinary valleys. Its upper limit there was 0.028 with principles from 15,000 pots, and 0.034 [0.017, 0.051] on 24 fresh valleys, so it may well fail. Then it stays as a safety device and is not counted.

The case for it is real: in valley 107 principles from the shelf scored 0.46 where the watcher scores 0.68, and even 15,000 free pots gave only 0.46.

## 7. Order of building

One step at a time. A step is accepted against the mind of the step before, on paired valleys. If it fails, it is taken out before the next begins.

| Step | What | Needs | Accepted if |
|---|---|---|---|
| 0 | `LayeredMind` with everything off and the watcher's own trial rate | the core | within 0.02 of the rival `watch`; the test of random draws passes |
| 1 | **the trial rate**: the watcher with a third of the trials, with and without the shelf in its memory. The winner is the rival of all later steps | step 0; for the shelf the hooks of the core | the one with the higher mean on 96 valleys. Not a layer |
| **Gate** | **result of the experiment on principles** | | section 10 |
| 2 | layers 3 and 4 **together**, `trust="fixed"`. In the same run: the same mind with `pit_sense="look"` | gate, step 1 | tests 1, 2 and 4 of section 5 for the pair; then the kill test of layer 4 for `"look"` against `"roots"` |
| 3 | time the mind | step 2 | at most 20 CPU s per 1,000 ticks |
| 4 | layer 5 | step 2 | kill test above |
| 5 | a start from the parent | step 2 | 0.02 |
| 6 | all together on new valleys: each layer off once, layers 3, 4 and 5 off as a group | all | a layer whose removal costs less than 0.02 goes, the least useful first. Then repeat |
| 7 | robustness: 20,000 ticks; reading costs one tick per testament (the newborn rests that long); 40 places | step 6 | reported, not a gate |

*Why are layers 3 and 4 one step?* An earlier text built layer 3 alone, expected it to fail, and gave it a second chance if its interval reached the line. With a half-width of 0.047 any mean above 0.003 would have earned that chance, so the test could hardly fail.
And principles without pit sense really are no better than the rival (0.009), so alone they would have to go although the pair is worth 0.11. Now there is one test for the pair and **no second chance**. If the pair fails, layers 3, 4 and 5 all go and the mind of step 1 stays.
If the learner carries no state there is no layer 4 (section 6). Then layer 3 stands alone, takes test 1 alone, and will probably fail it.

*An idea for later, weaker than it looked.* Layers 2 and 3 failed in different valleys: principles lost by 0.29 in valley 107 and won by 0.22 in valley 105. Let the regression give a second promise in the formula, with its own `k` and `c` from layer 5.
Always following the better of the two would bring 0.07 over layer 2. That is with hindsight, so it is an upper limit. It would also give self-doubt a real job.

**Seeds.** Tuning on 100-107 only. Each step gets its own 48 valleys (96 for step 1): `stable_seed("craft", "mind/<step>", n)`. Rule and settings are committed before the run. After switching a layer off, trust and trial rate are tuned again with the same effort.

**What 48 valleys can show**, one run each, from the spread in the ceiling study:

| Comparison | Half-width of the interval |
|---|---|
| a chooser of trials against the watcher with a third of the trials | 0.019 (0.014 with 96), from the fresh valleys |
| the same against that watcher with the shelf | 0.018 (0.013 with 96), from the fresh valleys |
| principles with pit sense against the watcher with a third of the trials | 0.025, from the fresh valleys and free pots; 0.03 to 0.05 with a shelf |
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
| 4 Pit sense: 16 variations and about 36 known recipes per decision | | 8 (timed parts), if the food of the known recipes is kept per root. Worked out anew at each decision they alone cost 10 more |
| 5 Self-doubt | 6 | 0 |
| Shelf, shared | 27,600 at most | |
| **Together** | | **about 15; limit 30** |

These are sums of parts, not a timed mind. Step 3 times it. If it exceeds 20, cut in this order: 60 roots, 8 variations, think a pit over only after news or one time in five.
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

1. **Ground that people can exhaust together.** This is built ([growth.md](growth.md)). There the oracle, which does what is best for one person, is not the best a village can do. One that spares tired ground made 1.2 times as much
   ([1.005, 1.405], tuning valleys). So there is room of about 0.2 for looking ahead, for expecting where others will dig, and for agreeing. None of these layers can earn anything in today's valley.
2. **Principles that slowly change.** This gives work to four things that have none today: noticing change, forgetting, experiments, and doubt about what the dead left. It breaks the promise of DESIGN.md that principles last for ever, so it must be a switch, off by default.

For either change do first what was done here: build the perfect version of the layer and measure it. Below 0.03 nothing is built. In today's world we would not add a sixth layer.

## 10. What waits for the experiment on principles

Layers 3, 4 and 5 wait. Layer 1, the trial rate and the shelf do not. The experiment hands each learner 15,000 pots and lets villagers use the result with the look of the pit only.

| It finds | Then |
|---|---|
| a learner told nothing, not prepared elsewhere, that beats **the book of average recipes** made from the same pots by 0.05, lower end above 0, and scores at least 0.50 | form B. Layer 4 only if the learner carries a state; without it layer 3 must pass alone |
| a learner that scores well but not better than that book | **no principles were learned.** Layers 3 to 5 are not built, whatever the score |
| only one prepared on other valleys does | form B under its own name. Layer 2 and the rivals get the same preparation |
| only the fitter told the form does | **the owner decides** (DESIGN.md, section 13, question 4). The question must name both gifts: the form, and what each treatment does on average over all valleys. If yes: form A, called `told_form_and_averages`, and the answer to "can principles be learned?" stays no |
| none, or the owner says no | layers 3, 4 and 5 are not built |

*Why not a line of 0.40, as an earlier text said?* Because a book of average recipes, chosen by the look and holding no principle at all, clears it: 0.61 on the experiment's own valleys 100-111 and 0.51 on its 32 tuning valleys. The best learner told nothing had 0.66 and 0.56 there.
(These are the experiment's tuning numbers from `work/lab-principles`, not its result.) A test that every candidate passes is not a test. The experiment has the right rival in its third claim, and the gate now asks for the same.

*Why then also a number, and one above the experiment's 0.30?* The fitter told the form gives both numbers, on different valleys. Principles that score 0.26 with the look only give 0.55 in a full mind, below the watcher. Principles that score 0.55 give 0.79.
In between, 0.05 over the watcher needs about 0.4, and 0.05 over the cheap rival of section 4 about 0.5. This is a straight line through two points, both from the fitter told the form, so check it: put the winner's result into the ordinary stack (`layers/mind.py`, `head=`; form B needs an adapter) on eight tuning valleys before building anything.
The winner must also reach this with about 13,000 pots from the shelf and with a fit that costs less than 0.2 s at birth. A run has about 440 births, so a fit of minutes is of no use.

**If they are not built**, what takes their place:
- for principles: nothing yet. The ranker of layer 2 did not beat a lower trial rate;
- for pit sense: averages of what was tasted, as today;
- for self-doubt: the share of one's own trials that beat the usual recipe. If it stays under 5% over 20 trials, trials are halved. This is a line of code, not a layer.

That mind has **no new layer**: it is the watcher with a better trial rate, and we would say so. A new one would have to come from a better chooser of trials, for which there is room of up to 0.17, or from a change of the world (section 9).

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

- Layer 2 is ahead in eight of eight valleys (0.02 to 0.18). It is the best of five variants tried. On 24 fresh valleys 0.031 of the 0.069 was left (section 13).
- The gain of the watcher with the shelf comes from a single valley (0.28 in 102).
- The two probes use different engines (compiled and Python). Their watchers differ by -0.008 [-0.058, 0.041], so comparing across them is rough.
- In both, the dead person's will is read at no cost in time.

To run them, work on copies:

    cp -r docs/world/prototype /tmp/probe && cp docs/world/layers/*.py docs/world/layers/fast.c docs/world/layers/settings.json docs/world/mind/*.* /tmp/probe
    cd /tmp/probe && export OMP_NUM_THREADS=1
    python probe_table.py                    # the tables above, from the recorded runs
    python grad.py                           # the gradient against torch, and its time
    python shelf.py "[100]"                  # prints one line per valley, about 3 CPU minutes each
    python rank.py "[108]"                   # adds to rank.jsonl, about 3 CPU minutes per valley

## 12. What is not known

- Whether principles can be learned without being told their form. All numbers on principles used that hint.
- Whether private minds do as well as the shared principles of the probe. Fifty people with slightly different errors may do better, because they do not all make the same mistake, or worse.
- Whether the settings are right. Trust, trial rate and number of roots were chosen on eight valleys at most.
- Whether principles from a legal shelf can beat a watcher with a third of the trials at all. This is now the central test.
- Whether the gains add up. Principles and pit sense did in the ceiling study. Principles and choice of trials did not: they replace each other. **So the finished mind will have three new layers at most, and perhaps none.**
- Whether anything here carries over to another world.

## 13. The attack, on fresh valleys

Done by somebody who did not write this document. Code, runs and the changed line of the compiled engine are in [mind/attack/](mind/attack/). The tables of the ceiling study were made again from `layers/results.jsonl` and agree to the last digit.

**Fewer trials, and layer 2.** Frozen prototype, valleys 15000-15023, one run each. The shelf is the legal one: own pots of the last 100 dead.

| Arm | Score | Over the watcher | Over the watcher with a third of the trials |
|---|---|---|---|
| Watcher | 0.588 | | -0.044 [-0.070, -0.017] |
| **Watcher with a third of the trials** | **0.631** | **+0.044 [0.017, 0.070]** | |
| Watcher with the shelf in its memory | 0.601 | +0.013 [-0.001, 0.027] | -0.030 [-0.058, -0.003] |
| The same with a third of the trials | 0.640 | +0.052 [0.021, 0.083] | +0.008 [-0.013, 0.030] |
| Layer 2 as designed | 0.619 | +0.031 [0.004, 0.058] | -0.012 [-0.037, 0.012] |
| Layer 2 with a third of the trials | 0.639 | +0.051 [0.023, 0.080] | +0.007 [-0.020, 0.035] |

**Upper limits.** Compiled engine, two runs each.

| Arm | Valleys | Score | Over the watcher |
|---|---|---|---|
| Watcher with a third of the trials | 15000-15047 | 0.635 | +0.049 [0.027, 0.072] |
| The same, reading every pot of the village, the living included (**not legal**) | 15000-15047 | 0.689 | +0.104 [0.079, 0.128] |
| Perfect trials, best of 20 (the ceiling study's) | 15000-15047 | 0.783 | +0.198 [0.182, 0.214] |
| Perfect trials, best of layer 2's own 40 | 15000-15047 | 0.816 | +0.230 [0.206, 0.254] |
| Ordinary stack, principles from 15,000 free pots | 15000-15023 | 0.730 | +0.146 [0.116, 0.176] |
| The same without pit sense | 15000-15023 | 0.628 | +0.045 [0.002, 0.088] |
| The same with pit sense and perfect self-doubt | 15000-15023 | 0.764 | +0.180 [0.148, 0.212] |

The 0.190 of the ceiling study is 0.146 here. Pit sense and self-doubt hold.

**How the third was chosen.** Three rates (0, a third, double) were looked at on 15000-15023 first. A third was then best of five on the tuning valleys for the watcher that reads every pot, but *not* for the plain watcher, where it brought only 0.002 there and 0.7 was best. It was confirmed on
15024-15047, which nobody had looked at: +0.064 [0.031, 0.096]. No trials at all is far worse (-0.198). The rate at which layer 2 runs was added after its first result had been seen.

To run: copy as in section 11, add `docs/world/mind/attack/*`, then `patch -p1 < fast_wide.patch`, and

    python watch.py "[15000]" watch,watch_few,shelf_few,rank_few out.jsonl          # about 90 CPU seconds
    python engine.py "[15000]" watch,watch_tr33,wide_when out.jsonl                 # a few seconds
    python compare.py watch_few watch-15000-15023.jsonl                             # the table above

**Nothing here is new as a method.** Layer 2 is a linear bandit with a value of information. The shelf is experience replay from other people's lives. Layer 3 is a model fitted to pooled data, layer 4 a particle filter, layer 5 a calibration of one's own forecasts. If something is to be claimed as new, it can only be a finding
about a village that passes such things on, and it needs its own search of the literature and its own frozen experiment.

## Open objections

Not settled by the attack. Each one should be answered before the step it names.

1. **All claims against "the watcher" elsewhere in the project use a rival that is not at its best.** The experiment on principles, the gates of the world and the ceiling study do. A watcher with a third of the trials belongs into the list of rivals of the core (step 1).
2. **The third may not be the best rate.** The tuning valleys do not agree with the fresh ones. Tune it over a few values, and the number of young trials apart from the old ones, on more than eight valleys (step 1).
3. **Pots are counted twice.** With pit sense a tasted pot enters `W` and `Y` and also bends the roots that make `h`. So a lucky pot counts for more than one. The ceiling study does the same, so its numbers hold for this formula, but a version that counts once was not tried (step 2).
4. **What form A is told is large and its worth is unknown.** It gets what each treatment does on average, 78 numbers, not only the form. Nobody has fitted the form without them. If the fit fails without them, "told the form" is the wrong name for what is being asked of the owner (gate).
5. **The luck of a pot is a hidden number.** Layers 2, 4 and 5 use 0.12, 0.15, 0.2, 0.25 and 0.45, which are close to the true noise of the world. The watcher is told none of them. They should be learned from repeated pots, or be named as inborn knowledge (steps 2 and 4).
6. **The shelf probe lets people know things too early.** Principles fitted at tick 3,600 are held by everybody from tick 0. Scoring starts at 4,000, so the harm is small, but it leans the right way for layer 3. It also gives all people the same fit (step 2).
7. **The shelf costs nobody any time.** A hundred testaments are read at birth for free. Step 7 charges one tick each. This should be known before step 2 is called a success, since the shelf has so far brought a plain watcher nothing (0.008).
8. **Test 5 of layer 3 cannot decide.** Twelve valleys, and one valley of eight moved by 0.3 in the probe. A fall of 0.03 cannot be seen that way. It needs more valleys or a wider line.
9. **The line between look-only scores and full scores** rests on two points from one kind of fitter, and a learner without a state cannot have pit sense, which gave most of the gain. For such a learner the line is too kind (gate).
10. **The cost is a sum of parts.** 15 CPU seconds hold only if the food of known recipes is kept for each root (21,000 numbers per person). Without that it is about 25, near the limit of 30 (step 3).
11. **A better chooser of trials is still wanted.** Perfect choice is worth 0.17 even to the best rival, and the regression reached almost none of it. It accepted nine of ten trials it was offered. Whether a stricter rule or a better model helps was not tried, and must not be tuned on valleys 15000-15047.
12. **The gain of 1.2 on exhausted ground** (section 9) comes from tuning valleys, and its interval begins at 1.005. It is a reason to look, not a reason to build.
