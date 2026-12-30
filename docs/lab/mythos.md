# Mythos: knowledge stored in the fixed points of the village's own forgetting

**Question.** Can the bias that destroys rare knowledge protect it?

## The idea

One small, noisy memory is shared by all villagers. Every night of recall and every
retelling is one pass through it. Its errors are not random: they pull a scene toward what
is ordinary, so a strange fact ("this berry looks edible and kills") is corrected away.

The idea uses that pull. Tell the strange fact as a different, ordinary story, one that the
memory restores whenever it is slightly damaged. The listener undoes the substitution. This
needs no negotiated convention, because speaker and listener share the weights from which
the story book is computed.

## The mechanism as built (`mechanism.py`)

A scene is 14 discrete tokens: 8 of appearance and 6 effects with 4 values. Effects follow a
hidden rule of the appearance, except that each breaks it with probability 0.12.

1. **Memory.** 40 inputs, a trace of 10 bounded numbers with noise 0.35, a sampled scene out.
   Trained only to reconstruct first-hand scenes: 3000 batches of 256.
2. **Dream.** 4096 random scenes drift through the memory 25 times. The ones it changes least
   are kept, and a far-apart subset becomes the book.
3. **Expect.** For each of the 256 appearances, the effects drift with the appearance held
   fixed; the most frequent end state is what "everyone would assume". The random seed is
   fixed, so all heads agree exactly. (The inventor named this version but had not run it.)
4. **Speak.** Code only the surprise, the difference between truth and expectation. The k-th
   most common surprise is told as story k.
5. **Listen.** Simulate one's own retelling of every story for 1, 3, 6 and 12 hops, then pick
   the most likely surprise given all witnesses.
6. **Translate.** When the shared memory is retrained, the book and the expectations change.
   Each head reads its canon with the old book and retells it with the new one. (New: the
   inventor designed this step but did not build it.)
7. **Lineage weights.** Near-identical witnesses can share one vote. Built, tuned, and left
   off: it lowered lifetimes in every setting tried, for this mechanism and for literal gossip.

## The three measurements (`arms.py`, `village.py`)

- **Telling.** 1000 facts, 6 independent lines of descent, up to 50 retellings. The metric is
  the share of rule-breaking effects recovered; overall accuracy is always reported too.
- **Canon.** Four times the memory is trained further (600 batches of new experience) while
  stories are alive, with 12 retellings per generation. The metric is the share of the canon
  (exceptions understood in the first generation) lost per generation, as a geometric mean.
- **Village.** 32 agents, 96 kinds of plants, 240 nights, births and deaths. It starts knowing
  nothing. An effect becomes known when somebody eats and is surprised, or is found dead by
  three neighbours. Agents rest when fed, else eat the best-looking offer, else gather, which
  is safe but not enough to live on. All arms share this policy and all luck that does not
  depend on their acts; only the source of beliefs differs. Life is agent-nights per death.

The arms are the mechanism, five ablations (book of lived scenes, alien book, no expectation,
nearest-story listening, no translation) and seven controls:

- `random_code`: random strings in the same memory, filtered for stability under it.
- `split_memory`: two memories with the same total capacity, one for life, one for tradition.
- `extra_memory`: a second, full-size memory for free.
- `literal`: say what happened, one vote per witness.
- `plain`: the eat, rest and gather controller. It knows the rule and hears nobody.
- `taboo`: never touch a thing about which any tale exists, and ignore what the tale says.
- `exact`: writing. An upper bound for any code.

`taboo` was the control nobody had named. The design assumes that the pointer from a story to
the real object arrives intact. That pointer is itself a lossless bit: "somebody was surprised
by this".

## Changes from the inventor's design

- Expectations are shared by a fixed seed rather than sampled by one party.
- Book sizes are chosen on tuning seeds. The inventor chose them on the test facts.
- In the village every head re-reads and retells its own canon every night (`refresh=1`).
  This is his "rehearsal is retelling to oneself"; without it the mechanism fails there.
- Two claims were added to his five conditions, because the lab requires an ablation of each
  load-bearing part and the strongest simple control: dreaming against a book of scenes people
  saw, and the mechanism against `taboo`.
- Left out: the policy learned from reward (the policy is fixed), and speaker and listener
  trained end to end, which the inventor had already tried and dropped.

## Tuning record (seeds 0 to 7 only)

Telling, 3 seeds, exceptions recovered after 12 hops with 6 lineages:

| book size | 19 | 32 | 64 | 96 | 150 | 200 | 300 | 450 |
|---|---|---|---|---|---|---|---|---|
| own dreams | .480 | .524 | .612 | .697 | .840 | **.870** | .863 | .841 |
| lived scenes | .481 | .524 | .612 | .695 | .836 | .859 | **.877** | .873 |
| alien dreams | .463 | .492 | .557 | .601 | .663 | .675 | .685 | **.704** |
| random strings | .466 | .498 | .570 | .632 | .727 | .735 | .747 | .754 |
| random strings, stable ones | .477 | .516 | .592 | .671 | .776 | .787 | .798 | **.805** |
| extra memory, trained on noise | | | .611 | .694 | .811 | .822 | .829 | **.842** |
| split 3 life / 7 tradition | | | .342 | .399 | .433 | .462 | .457 | **.469** |
| split 4 / 6 | | | .407 | .431 | .443 | .439 | .433 | .465 |
| split 5 / 5 | | | .422 | .436 | .456 | .439 | .437 | .439 |
| split 6 / 4 | | | .353 | .343 | .344 | .362 | .358 | .352 |
| split 7 / 3 | | | .187 | .209 | .204 | .196 | .212 | .200 |
| split 8 / 2 | | | .104 | .107 | .109 | .122 | .110 | .091 |

Two more settings were tried for every book: 25% of the memory's training spent rehearsing
the book, at sizes 32 and 96. It never beat the best unrehearsed size. The separate memories
were also trained on nothing but their own book (sizes 96 and 200, some splits only 96):
at best .799 for the extra memory and .443 for a split. So each book had 10 settings, random
strings 20, the extra memory 8 and the split 43.

Village, 8 seeds, food plentiful, mean life in nights by how often a head retells its canon:

| retell every | never | 30 | 10 | 3 | 1 night |
|---|---|---|---|---|---|
| mythos (book of 96) | 43.3 | 50.0 | 57.8 | 61.4 | **64.2** |
| mythos, lineage weights | 43.1 | 47.5 | 51.3 | 54.4 | 59.3 |
| literal | 45.7 | 45.9 | 45.8 | 45.7 | **47.2** |
| literal, lineage weights | 44.6 | 45.3 | 44.3 | 43.8 | 43.8 |
| random strings (450) | 37.4 | | | 44.2 | 52.1 |
| lived scenes (300) | 38.3 | | | 57.6 | 64.3 |
| exact | 67.2 | | | 67.4 | 67.7 |

Taboo about deadly, also sickening, or also poor things: 70.1, 71.4, **71.5**.

**The world was changed once, before freezing, and the reason matters.** The first village
offered three plants a day. There `taboo` (71.5) beat even perfect writing (67.7), so that
world cannot say anything about codes: refusing everything suspicious costs nothing. The claims
use one offer a day, where refusing food costs. Mythos had been measured in both worlds when
this was decided:

| life in nights | plain | literal | taboo | mythos | exact |
|---|---|---|---|---|---|
| 1 offer a day (used for claims) | 34.2 | 36.2 | 38.0 | 47.0 | 48.8 |
| 2 offers | 40.4 | 44.5 | 66.6 | 61.8 | 65.7 |
| 3 offers (reported as `_plenty`) | 36.7, 41.1 (2 seeds) | 47.2 | 71.5 | 64.2 | 67.7 |

Settings were not retuned for the scarce world, except book size: mythos 45.9, 46.5, 46.9 and
47.0 at 32, 64, 96 and 200 stories; random strings 42.3, 41.6 and 41.1 at 32, 64 and 96.

Canon, 2 seeds: 2.8% lost per generation with translation, 45% without. As a harder check,
replacing the memory each generation by a fresh network of the same world lost 3.9%.

At freezing time the tuning runs predicted that two claims would fail: the margin over random
strings (about .07 against a required .15) and dreaming against lived scenes (about zero). The
thresholds stay as the inventor set them.

## Result: killed

Full run, once, seeds 1000 to 1015, claims frozen in commit 7c3a0ab. No bug has been found
since, and nothing was rerun. The only later code change made the smoke scale smaller.

| claim | needed | gain | 95% interval | status |
|---|---|---|---|---|
| own dreams beat random strings in the same memory | 0.15 | 0.051 | 0.036 to 0.065 | **refuted** |
| one memory beats the best equal split | 0.15 | 0.404 | 0.377 to 0.431 | supported |
| the dreams must be one's own | 0.10 | 0.142 | 0.125 to 0.158 | supported |
| lives are 15% longer than with literal gossip (log) | 0.140 | 0.290 | 0.246 to 0.334 | supported |
| lives are longer than with the plain controller (log) | 0 | 0.315 | 0.273 to 0.356 | supported |
| canon lost per generation | at most 0.10 | 0.033 | 0.026 to 0.040 | supported |
| dreaming beats picking scenes people saw | 0 | -0.000 | -0.007 to 0.007 | undecided |
| reading a tale beats fearing whatever has a tale (log) | 0 | 0.183 | 0.135 to 0.231 | supported |

Means over 16 seeds. "6 lines" and "1 line" are the independent lineages the listener hears.

| arm | exceptions, 12 hops, 6 lines | accuracy, same | exceptions, 50 hops, 6 lines | exceptions, 12 hops, 1 line | life, scarce | life, plenty |
|---|---|---|---|---|---|---|
| mythos | .867 | .978 | .597 | .603 | 51.1 | 66.9 |
| lived_book | .868 | .973 | .572 | .606 | | |
| alien_book | .726 | .913 | .364 | .353 | | |
| no_expectation | .374 | .732 | .316 | .305 | | |
| nearest_story | .824 | .956 | .561 | .572 | | |
| no_translation | .867 | .978 | .597 | .603 | 33.2 | |
| random_code | .817 | .944 | .436 | .437 | | |
| split_memory | .463 | .808 | .408 | .407 | | |
| extra_memory | .849 | .968 | .629 | .679 | | |
| literal | .041 | .886 | .007 | .075 | 38.2 | 47.3 |
| plain | | | | | 37.3 | 45.9 |
| taboo | | | | | 42.8 | 72.9 |
| exact | 1 | 1 | 1 | 1 | 53.3 | 70.3 |

Without translation 41% of the canon is lost per generation, and people live shorter lives
than with no testimony at all, because they act on stories they misread.

### What killed it

1. **Random strings do almost as well.** The inventor measured .47 for them. With a shared
   expectation and a book of 450 strings they reach .82. Most of the gain comes from coding
   the surprise (.37 without it, .87 with it), not from telling it as an ordinary story.
2. **Dreaming adds nothing measurable.** A book of far-apart scenes that people actually saw,
   filtered for stability in the same way, is as good to within .007. The stories do have to
   be ordinary for this mind (alien stories lose .14), but the mind's own dynamics are not
   needed to find them.

### What held up

- Coding surprises against a shared expectation, plus translation when the shared memory
  changes. In the scarce village this gives lives within 4% of perfect writing.
- Translation was the inventor's own guess for "the most likely place for it to die". It works.

A reader may be tempted by two numbers that were not claims. With a single lineage the margin
over random strings is .166 (.142 to .190), and after 50 hops with six it is .162 (.145 to
.178). They suggest that ordinary stories matter when redundancy is low. They were noticed
after the run and need their own frozen test, with `lived_book` as the contender.

## What this does not show

- Village gains depend on scarcity. Where food is plentiful, `taboo` beats mythos (log life
  -0.088, -0.125 to -0.051), and beats perfect writing too. The scarce world was chosen on
  tuning seeds after seeing this.
- Random strings did not enter the village in the full run. On tuning seeds, in the scarce world,
  the best of three book sizes gave 42 nights against 47.
- One network is shared by all heads, bit for bit. Agents with individual brains would not
  agree on books or expectations. This was not tested.
- The pointer from a story to its object is never damaged.
- The shared memory trains on complete scenes of the wider world, which villagers are assumed
  to have seen. In the village itself they learn one effect at a time.
- A free second memory of full size is not clearly worse: equal with six lines (.849), better
  with one (.679 against .603).
- With a single line, overall accuracy of mythos falls below literal telling by 25 hops
  (.791 against .831), because a misread story is a confident error.
- The two worlds of a pair (1000 with 1001, and so on) serve as each other's alien mind, so the
  gains in that one claim are not fully independent across seeds.
- `no_expectation` and `nearest_story` use the settings tuned for the mechanism, not their own.
- The run took 1989 CPU seconds on an overloaded machine, about twice the lab's target.

## Closest prior work

As listed by the inventor, who read mostly abstracts; not checked again here.

- MESH and Vector-HaSH (Sharma, Chandra, Chaudhuri, Fiete, arXiv 2202.00159): arbitrary content
  attached to existing fixed points of a purpose-built circuit inside one brain. The closest.
- Radhakrishnan, Belkin, Uhler (arXiv 1909.12362): iterating a trained autoencoder recovers
  training examples as attractors, the effect used here.
- Ziegler, Deng, Rush (arXiv 1909.01496): sender and receiver share a language model and hide
  bits in natural text, over a clean channel.
- Griffiths and Kalish (2007): iterated learning converges to the learners' prior.
- Perez et al. (arXiv 2407.04503): attractors in chains of retelling by language models.

## Independent review

By a second agent who did not build the experiment. **The verdict "killed" stands.** No bug
explains it. The claims were frozen at 16:26 (7c3a0ab) and the result recorded at 17:30
(c6b47bc); between them and since, only the smoke scale changed. Intervals below are 95%,
paired by seed. The controls are in `review.py`, with known-answer tests in
`tests/lab/test_mythos_review.py`; `python -m kronos_lab.experiments.mythos.review main 5000`
reprints one seed. None of them is part of the frozen claims.

### Reproduction, seeds 5000 to 5007

| claim | gain | interval | status |
|---|---|---|---|
| own dreams beat random strings (needs 0.15) | 0.057 | 0.036 to 0.077 | **refuted** |
| one memory beats the best equal split (0.15) | 0.381 | 0.322 to 0.441 | supported |
| the dreams must be one's own (0.10) | 0.143 | 0.118 to 0.168 | supported |
| 15% longer lives than literal gossip (0.140) | 0.204 | 0.143 to 0.264 | supported, barely |
| longer lives than plain (0) | 0.230 | 0.163 to 0.297 | supported |
| canon lost per generation (at most 0.10) | 0.029 | 0.023 to 0.035 | supported |
| dreaming beats lived scenes (0) | -0.001 | -0.013 to 0.011 | undecided |
| reading a tale beats taboo (0) | 0.178 | 0.094 to 0.262 | supported |

All eight statuses are the same as in the full run.

### Why random strings do well

A random string starts with 3.65 effects of 6 that nobody would expect. After 12 retellings
0.62 are left, about the same as for a dreamed story (0.54). The memory turns random strings
into ordinary stories by itself, and a listener who simulates his own retelling knows which.
So surprises do end up near the memory's stable points in both arms; choosing those points in
advance is what adds little. (Two tuning seeds, a description, not a test.)

### A stronger control: ordinary stories without dreams

`ordinary`: story k is "a thing that looks like this and is exactly as everyone would assume".
It needs only the expectation that all arms already share: no drifting, nothing witnessed. It
had 5 book sizes in tuning, against 10 settings for mythos. `separable` is plain code design:
simulate the memory and greedily keep the stories that are confused least. `careful` is
literal gossip with a listener that simulates retelling, which the literal arm lacked.

Seeds 5000 to 5007. Lives are in the scarce village; the gain is mythos minus the control.

| arm | exceptions, 12 hops, 6 lines | mythos minus it | 1 line | 50 hops, 6 lines | nights | mythos minus it (log) |
|---|---|---|---|---|---|---|
| mythos | .850 | | .588 | .592 | 49.4 | |
| **ordinary** | **.869** | **-.019 (-.023, -.016)** | .646 | .639 | 49.8 | -.006 (-.027, .015) |
| separable, from ordinary | .871 | -.021 (-.028, -.015) | .663 | .623 | | |
| separable, from dreams | .883 | -.033 (-.045, -.021) | .619 | .492 | | |
| separable, from lived scenes | .883 | -.033 (-.045, -.021) | .609 | .450 | | |
| separable, from random strings | .822 | .028 (.016, .040) | .500 | .387 | 47.2 | .044 (.020, .069) |
| random strings, 32 stories in the village | .793 | .057 (.036, .077) | .418 | .416 | 47.4 | .043 (.032, .055) |
| lived scenes, 200 stories in the village | .851 | -.001 (-.013, .011) | .590 | .558 | 49.5 | .002 (-.014, .017) |
| literal, careful listener | .088 | .762 (.741, .782) | .055 | .027 | 38.9 | .228 (.163, .293) |
| taboo about deadly things only | | | | | 44.6 | .103 (.051, .156) |

In this world dreaming is not just unproven, it is beaten by a one-line book. The post hoc
advantage with one line also belongs to `ordinary`, which is .058 (.037, .078) better there.
In the village, random strings already give 47.4 of the 49.4 nights.

One unfairness was found. `taboo` was tuned where food is plentiful (`dread=2`) and then used
where it is scarce, where shunning merely poor food is costly. With `dread=0`, chosen on seeds 0
to 7 in the scarce world, its gap to mythos falls from .178 to .103. The claim still holds.
The frozen arm was left as it is, so that `result.json` keeps describing the code.

### Another world: only 16 kinds of appearance

The mechanism needs many ordinary stories. In `FamilyWorld` the last four appearance tokens
repeat the first four, so ordinary life has 16 scenes instead of 256. The exception rate is
the same. Book sizes were retuned on seeds below 1000 for telling and again for the village.
Village sizes were retuned after a first held-out run had shown `ordinary` doing badly with its
telling size (37.3 nights); the table has the retuned values.

| arm | exceptions, 12 hops, 6 lines (16 seeds) | mythos minus it | nights (8 seeds) | mythos minus it (log) |
|---|---|---|---|---|
| mythos | .699 | | 47.6 | |
| lived scenes | .686 | .013 (-.001, .028) | 47.8 | -.004 (-.014, .007) |
| random strings | .608 | .091 (.079, .102) | 41.8 | .128 (.100, .156) |
| ordinary | .629 | .070 (.050, .090) | 43.7 | .089 (.062, .115) |
| alien dreams | .516 | .183 (.165, .201) | | |
| separable, from dreams | .761 | -.062 (-.075, -.049) | | |
| separable, from lived scenes | .752 | -.053 (-.072, -.035) | | |
| literal | .158 | .541 (.520, .562) | 41.1 | .151 (.113, .188) |
| taboo about deadly things only | | | 44.8 | .069 (.017, .122) |
| exact | 1 | | 50.3 | -.052 (-.078, -.026) |

- The killing result holds: the margin over random strings is larger but still below .15.
- Dreaming still does not beat lived scenes, with either way of choosing the book
  (.008, -.003 to .020, with `separable`).
- `ordinary` loses its lead here: most of its 256 appearances do not exist in this world, so
  the memory never learned to keep them. A book has to come from scenes the memory knows.
- The gain over literal gossip is no longer clearly above 15% (.113 against .140 needed).

### What the evidence supports

Surprises coded against a shared expectation survive a lossy shared memory far better than
literal reports, if the code words are scenes that memory finds ordinary and the listener
knows how it distorts. Where the scenes come from does not matter: dreams, witnessed scenes and,
in a varied world, the expectation itself all serve. All of this assumes identical brains and an
undamaged pointer from tale to object, which the reviewer did not relax either.

### Prior work, checked

- MESH (arXiv 2202.00159) is by Sharma, Chandra and Fiete; Chaudhuri joins on the later
  Vector-HaSH paper (Nature, 2025). It ties arbitrary content to predetermined stable states.
- Goldfeld, Bresler, Polyanskiy, "Information storage in the stochastic Ising model" (arXiv
  1805.03027). **The closest in principle, and missing from the inventor's list**: a medium that
  keeps relaxing stores information by coding over its own stable configurations.
- Singh and Datta, "Information transmission under Markovian noise" (arXiv 2409.17743): how much
  survives n uses of the same channel, in terms of the part of the state space it preserves.
- Perez et al. (arXiv 2407.04503) and Mohamed et al., "LLM as a Broken Telephone" (arXiv
  2502.20258) measure the loss in retelling chains; neither uses the attractors as a code.

Abstracts and search summaries were read, not full papers. No source was found that codes
surprises against a shared learned memory in its own ordinary scenes and translates them when
the memory is retrained. That combination may be new; the principle of storing in stable states
of the noise is not.
