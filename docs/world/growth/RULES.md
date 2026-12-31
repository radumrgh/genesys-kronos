# Food that matters: reasoning and pass rules

Written and committed before any run of a changed world. Later additions go to the end, dated by commit, with the reason.

## Why the two earlier repairs failed

In the world as it stands a person at the strength of a lone learner makes about twice what a body burns, and a watcher
about three times. With 50 fixed places that ratio cannot move. Raising the cost of living takes the same amount from
everybody, so the lone learner reaches the edge first. No constant can make 2 "enough" and 3 "not too much".

What is needed is a scarcity that depends on how many people there are. Then a small village of lone learners lives
well enough, a large village of watchers lives no better per head, and what knowledge buys is *people*. If a root shrinks
as 1 / (1 + diggers / land), a village grows until food per head only just replaces the dead. With q the food a person
would make on empty land and m what is needed to live and replace oneself, it stops at

    people = land * (q / m - 1)

From the recorded runs q is about 0.0085 at random, 0.009 for the rule, 0.02 alone, 0.03 watching, 0.05 for the oracle;
m is a little over the burn of 0.01, say 0.0125. That predicts scores of about 0.2 alone and 0.5 watching. So G2 is the
rule most at risk, and it is why the designs are judged on it first.

A useful consequence: food is wasted only by people whose store is full, and nobody's store fills while there is room for a
child. So waste should vanish wherever the places are not all taken. For that reason low waste alone proves little,
and the rule about children below carries the weight.

## The three designs, in this order

1. **Room.** 200 places instead of 50. Nothing else. No constant is tuned. Expected to fail: pits are endless, so
   anyone who lives above the burn fills all 200 places and is in surplus again.
2. **Ground that recovers.** Room, and one ground under the whole valley. Every root dug takes from it, it recovers at a
   fixed pace, and a root is as big as the share recovered. A pit loses the size of the root, not one whole root. The
   size is the same at all pits, so no mind has to change: the best pit and the best recipe stay the best. A person sees
   how big the root is, so what it learns from a pot is the food per full root, as before; its body gets size times that.
3. **Crowded pits.** As 2, but each pit has its own ground. Now people must spread out. The size of a root at each
   pit is visible, and every mind multiplies the promise of a pit by it: one shared line, the same for all. Only
   tried if 2 fails on the tuning seeds.

In all three:
- a village starts with 50 people;
- migrants come as before, as if there were 50 places: 0.004 per tick for each place missing up to 50, only when nobody can
  afford a child. Otherwise 200 places would bring four times the migrants and keep the ignorant alive;
- with 50 places and no ground the world must give the prototype's food to the last digit (tested).

Tuned: `land` (digs per tick at which a root is half size) and `recover` (ticks), at most four settings per design, on
seeds 100-107 only. No controller is retuned.

## The score, defined anew

Food per place means nothing when places are never full. The land is the same in every arm of a seed, so:

    raw   = food the whole valley makes per tick, ticks 4,000-10,000
    score = (raw - random) / (oracle - random), per seed, then averaged

It says how much a village gets out of the same land. People-ticks lived is reported next to it on the same scale. It is not
the score because each migrant brings 100 ticks of life for free, which flatters the ignorant.

## Pass rules

Pass = the mean clears the line. Firm = the whole 95% t interval over seeds clears it. Ratios are averaged as logarithms.

| | Rule |
|---|---|
| G1 | fixed rule at most 0.4 |
| G2 | alone minus rule at least 0.15 |
| G3 | watching minus alone at least 0.15 |
| G4 | shared net and net ensemble each at most 0.8 |
| G7 | heaviest rival at most 30 CPU seconds per 1,000 ticks |
| F1, food binds | watching village: at least a third of deaths from hunger, or at most a third of food wasted |
| F2, knowing pays in children | both parts, below |
| F3, a lone learner survives | lone village: mean of at least 20 people, and at least 90% of newcomers are children, not migrants |
| F4, growth does not swamp knowledge | in watching villages the standard deviation over time of the population (means of 100 ticks) is at most half of the difference between the mean populations of watching and alone; and at most one watching village in ten ever falls below a quarter of its own mean |

**F2a, cause.** In a watching village one person in eight cannot watch (the existing arm `hermits`). Who is one is fixed by
the place and by nothing else, so it is a fair draw. Children per life of those who can watch, divided by the same for
those who cannot, is at least 1.25. All lives count, also those that end in infancy.

**F2b, degree.** In a plain watching village a person's knowledge is the expected food per tick of work of the pots it cooked
between ages 100 and 300 (luck and root size taken out), divided by the village average of the same 500 ticks. The
better half has at least 1.25 times as many children after age 300 as the worse half. Knowledge is measured before
the children, so children cannot cause it.

For both, lives that began in ticks 2,000-8,600 count, so that all are complete at 10,000. The world as it stands is
measured the same way, to show that the measure can fail.

A design that fails G1, G2, G3, F1 or F3 on the tuning seeds at all its settings is dropped, and the next is tried.
The first design that passes is frozen and measured once on fresh seeds from 12000: 24 seeds for the cheap arms, 12 for the shared
nets and the reference told the principles.

## Added after designs 1 and 2 ran on tuning seeds, before design 3 was written or run

*Design 1* failed as expected (F1: 58% wasted, 4% of deaths from hunger, places full).

*Design 2* (`land=4, recover=100`, 300 places so that places never bind) made food bind and made knowing pay in
children, but it failed G2 (0.097) and F3: 71% of the lone village's newcomers were migrants. The reason is the
law itself: with size = 1 / (1 + diggers / land) roots shrink from the first digger on, and 20 migrants already halve
them. The lone learner needs nearly full roots to live. By the formula above a larger `land` moves all villages alike
and does not change the score much; one more setting (`land=8, recover=30`, 600 places) is run to check that.

*Design 3 is therefore changed in one point.* Each pit has its own ground as planned, but the ground recovers at a
constant pace until it is full, not in proportion to what is missing. So a pit feeds a certain number of diggers with
full roots, and only beyond that number do roots shrink, in proportion. A small village is not crowded at all; a
large one is. The setting is `feeds`, digs per tick that the whole valley can bear at full size, a sixth at each pit.
First value 6: about 50 people, the old village. `recover` is 100. Prediction: people are proportional to food per
head at full roots, so alone about 0.2-0.25, watching 0.5-0.6, G4 as close to the line as before.

The shared line for all minds: the promise of a pit is multiplied by the visible size of its roots. It enters the rule,
the learners, the shared nets, the imitator, the oracle and the two that are told the principles. Nothing else changes.
At most four settings of `feeds`, `recover` and, only if know-how lives too long or too short, `stock`.

*A fault found while tuning.* The first runs of design 3 (`feeds=6`) were stopped and thrown away: a crowd digging in the
same tick could take more root than the ground held, up to twice what grows. Repaired, with a test that a crowd
cannot take more than grows. The numbers of `feeds` start over. Design 2 has the same fault, but there a tick's
diggers take a few percent of the ground at most, so its recorded runs stand.

*Design 2 is dropped.* Its second setting (`land=8, recover=30`) gave G2 = 0.074, so a larger land does not help, as the
formula said.

*Design 3, first setting* (`feeds=6, recover=100, stock=4500`, 400 places) passes G1, G2 (0.202), G3 (0.402), F1 (no food
wasted; 21% of deaths from hunger), F2b (1.60) and F4 on the tuning seeds. It fails the second half of F3: 87% of the lone
village's newcomers are children where 90% are asked. This is one valley of eight (102, where 1% are), too poor
for a lone learner even with full roots. The recorded runs of the world as it stands show the same: 84% over 24 valleys, six
of them below 85%. I set the line at 90% without looking at them. **The line is not moved**: F3 counts as failed
unless the fresh seeds say otherwise. By my own rule the design would now be dropped. I go on with it, because no design that
leaves full roots as they are can pass that line, and I say so here rather than change the rule. On the fresh
seeds the old world is run next to it for `alone`, so that both can be compared on the same valleys.

*Design 3, first setting, fails G4.* The net ensemble reaches about 0.87 on tuning seeds 100, 101, 104 and 105, all above or near
0.8; the run was stopped there. Reason: pits lose root *size*, so where roots are small a pit gives about three times
as many pots before it closes, and each pot is a lesson. The big village learns more per pit than it did in the old world.

*Second setting:* a pit loses one root per dig, however small (`whole_roots`), so `stock=4500` again means 4,500 pots, as in
the prototype. A crowded village then uses up its pits faster, and a small one is hardly touched. 500 places instead of
400, because the oracle filled 400 in one valley. All else as before.

*Second setting passes on the tuning seeds, but with no room in G4:* 0.792 (6 seeds) against 0.8; G2 is 0.204. In the world
as it stands these eight seeds give a low G2 (0.175, against 0.27 on 36 other seeds), so on fresh seeds G2 should have more
room and G4 less. *Third setting:* `stock=3000`, so that know-how expires sooner; all else as in the second. Between the two, the
one whose smaller margin over the lines of G2 and G4 is larger on the tuning seeds is frozen, provided G1-G3, F1 and F2b
pass. No fourth setting unless both fail.

*Third setting* (`stock=3000`): G2 0.217, G4 0.820. *Second setting*, all eight seeds: G2 0.204, G4 0.803. Both miss G4 on the
mean by a hair, and a smaller stock does not lower it. By the rule above the second has the better smaller margin (-0.003
against -0.020). No fourth setting is tried: nothing in the crowding law is left that should move G4.

*A fault in the scale, found while tuning.* In valley 103 the net ensemble beats the oracle (1.05). First guess, that food per root
should be planned instead of food per tick: wrong, such an oracle gets 1.009 [0.976, 1.041]. Second guess: the oracle does what
is best for one person, so everybody crowds the best pits and the ground of the others lies idle. An oracle that digs
where the ground is rested first (`steward`) makes 1.205 [1.005, 1.405] of the oracle's food. So 1 is not the top of this
scale. The verdicts stay on the scale fixed at the start (oracle = 1). The scale with the steward as 1 is printed next to it and
decides nothing.

## FROZEN

Design `crowded`: `N=500, feeds=6, recover=100, stock=4500, whole_roots`, all else as in the prototype's stage `base`. Hashes in
`frozen.sha256`. Fresh seeds 12000-12023: random, oracle, steward, rule, alone, imitator, watch, hermits. Seeds 12000-12011:
net, net2, and told_pooled if time allows. The old world on 12000-12023: random, oracle, rule, alone, watch, hermits, for comparison
of F1-F3. G1-G4, G7 and F1-F4 as at the top; F3 and G4 are expected to be at or beyond their lines. No reruns, no added
seeds.
