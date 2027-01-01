# The lab: eight architectures, eight kills, one follow-up that survived

Each experiment froze its claims in git before its one full run on unseen seeds. The verdict is computed
by code, and one refuted claim kills the idea. A second party then reproduced each result on fresh seeds,
built a stronger control and changed the world. All reviews upheld the verdict.

| Experiment | What killed it | What is worth keeping |
|---|---|---|
| [Mortmain](mortmain.md) | Under 5% better than a plain counting controller | |
| [Case Law](case_law.md) | Disputed cases no better than random ones; a written archive is better | Rules corrected by what they yield in food |
| [Farkas Minds](farkas.md) | Robust regression does better when people lie | Attributed statements, relations included, that each listener compiles into its own model |
| [Shared-Fate Mind](shared_fate.md) | Messages eat the gain (about 0.02-0.03, 0.05 needed); copying wins when several die together | A count of who is lost together, as a hint for whom to teach |
| [The Known Lie](known_lie.md) | Worlds not built for it leave too little to gain | |
| [Thick Present](thick_present.md) | Training adds nothing; a simple planner is better | A running trace of recent events at a place |
| [Zestrea](zestrea.md) | A library of elders' beliefs is better (0.31 to 0.24) | Elders leaving beliefs, not raw evidence (found after the result; tested on its own as Testament, below) |
| [Mythos](mythos.md) | Dreams beat random strings by 0.05, 0.15 needed | Telling only what is surprising, and re-encoding it when the shared model is retrained |

## The follow-up: Testament

[Testament](testament.md) gave the lead from Zestrea its own frozen test. All eight claims were supported,
and again on the reviewer's fresh seeds. What that means is narrower than it sounds:

- **What holds:** 104 numbers, written one death at a time, serve newborns better than a library of about
  3100 numbers from which each newborn must pick one elder (by 0.009 to 0.011 food).
- **What explains it:** the way of reading, not the object. A library whose newborns blend several elders
  does about as well. The method is online empirical Bayes, which is already known.
- **Where it fails:** it loses to the library by 0.021 when gardens are partly common to all, and one loud
  liar in 32 deaths ruins it unless each belief is capped.
- **Default for the village:** a library read by blending. The small object is for when memory is scarce
  or deaths are few, with a cap and a stored mean (the mean is untested).

## Measured on Craft: the price of copying

[The price of copying](price_of_copying.md) asked what copying costs the next generation. Killed: a village
of copiers eats 0.16 more, and at equal pots its heirs know no less (-0.015, 0.05 needed). What costs
knowledge is repeating, and people who never copy repeat just as much. Coverage predicts that cost on
average, but its rule does not carry over to a second world. A second party upheld the verdict and
narrowed it: looking at neighbours costs nothing, but only repeating the richest costs 0.051 [0.030, 0.072];
for a reader not told the form, repeats help; and the coverage claim was too easy.

## What the kills have in common

- The rival that won was nearly always simple: a count, an archive, a copy, a robust regression, a planner.
  Run that rival before building anything.
- Several gains were real but came from a plainer part of the design than the one the idea was named after.
- "Worth keeping" means a candidate for a new frozen test. None of these parts, Testament
  included, has been tested in the Kronos village.
