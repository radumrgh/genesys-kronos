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
