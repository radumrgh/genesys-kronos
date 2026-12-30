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
