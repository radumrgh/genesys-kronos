# Thick Present (Prezentul Gros)

**Question.** Can bodies coordinate because their futures touch before they do?

**Verdict:** not run yet. The claims are frozen in `claims.json`.

## The idea

One lattice covers space and imagined time, and one local rule runs all of it. The bottom
slice is the real world. Slice tau holds the same matter as it is imagined tau ticks from
now, moved by the function that moves real matter. Plans ("strands") have no channel to
each other: they influence each other only because their imagined mass occupies the same
future cells. A "self" is a plan, and plans divide when an imagined half of one could earn
an income nobody has claimed. An "institution" is a slow memory at a place that decides
what enters at the top of the future there.

## The world

A 12x12 torus with 5 sites. A site opens for one tick every 10 to 16 ticks, and an opening
pays only if at least 5 of the 12 bodies stand on it at that tick. Travel takes several
ticks, so the choice comes before the outcome. The measure is the fraction of openings
harvested. Four variants, eight worlds per seed (`arms.py`):

| world | what is known of the schedule | used for |
|---|---|---|
| known | every opening within the horizon | K1, K2, K3 |
| crowds | the same, with 6, 12 or 20 bodies, scored on ticks 60 to 120 | K4 |
| hidden | a sign at each site shows its next opening, readable within one cell. What was read stays at the place | K5, K6, K7 |
| places | nothing. Each site keeps one fixed gap of 13 to 20 ticks. Bodies die at 40 ticks and are replaced elsewhere. Scored on ticks 120 to 180 | K8 |

All randomness of the world, including the numbers that turn probabilities into moves, is
drawn from the seed before any arm acts, and every arm gets the same view.

## The mechanism as built

- `mechanism.py`, `Tissue`: mass climbs the time axis with `push`, value descends with
  `pull`, a strand is paid V(others + mine) - V(others) at each future cell, and a random
  subset of strands revises its flow in each sweep. After a tick everything shifts down one
  slice. Every operation has radius one in space and in imagined time.
- `selves.py`, `BuddingTissue`: ghost, fission, fusion.
- `place.py`, `PlaceMemory`: the axis is continued below zero as a trace of past openings.
  A Hebbian memory `h[x, lag]` associates that trace with an opening that is witnessed. Read
  against the trace it gives the openings that enter the top slice and the value beyond it. A
  predicted opening that nobody contradicts becomes past in turn, so a place keeps its rhythm
  while nobody is there.
- `learned.py`, `LearnedTissue`: one shared rule of about 5,500 weights reads a site and its six
  neighbours in space and imagined time and adds corrections to gain, income and eight free
  channels in every sweep. It starts at zero, where it equals the hand rule bit for bit.
- `train.py`: harvest is backpropagated through ten real ticks and all their sweeps. Bodies
  move by sampling and the gradient passes through their expected mass.

### What differs from the inventor's design

- **Cohesion (added).** The inventor lets a strand assume that all of it will be at every
  cell. I added a parameter that replaces part of that with the mass the strand really
  imagines there. It was in the search space of every arm of the hand rule. 0 is the
  inventor's rule.
- **The temperature gradient is gone.** The inventor had killed it himself. The gradient of
  the quorum slope went with it.
- **The learned rule reads 7 neighbours, not 27,** and mixes channels directly. The 3x3x3
  depthwise convolution cost about twice as much on this CPU.
- **Only the harvest signal trains it,** with the tissue's own imagined harvest as an optional
  helper. Arrival error and value consistency were not built.
- **The place memory is one-shot at first writing** and reads a 24 tick trace.

### Not built

Thickness gate per column, thresholds inherited and selected over generations, lineages with
separate income, narrow passages, a learned readout `g_theta` of the place memory (the
readout is a fixed product of trace and memory), and any combination of parts: the
learned rule was not combined with budding or with place memory.

## Controls

- `frozen_others`, `otherworld`, `uncoupled`: the other strand is seen at its present
  position, or replaced by that of another world, or not seen.
- `one_self`, `reshuffled`: one strand, or strand labels dealt again every tick.
- `never_descends`: the plan does not shift when time passes.
- `thin_6`, `thick_18`: other horizons at equal compute (horizon x sweeps = 72).
- `script_known`, `script_hidden`: the strongest simple control. Fixed teams walk to the first
  opening that a quorum of them can reach and no team has claimed, with instant global
  knowledge of the same view. With `scout="spare"`, bodies a team can do without go and read
  signs. I added that option because it raises the script from 0.53 to 0.64 on tuning seeds.
- `script_oracle`: the same script when the whole schedule is given.
- `best_fixed`, `two_selves`: fixed numbers of strands; the first is the best number and
  setting for each crowd size, the second one setting for all of them.
- `flat` (**the control the inventor named as decisive and never ran**): the same rule network
  with the same number of weights, the same state size, senses and sweeps, but its third axis
  is a stack of plain layers. No mass climbs, no value descends, nothing shifts.
- `learned_frozen`: the trained tissue with the contact cut at test time.
- `place_wiped`: the slow memory is cleared once, at tick 120. The trace and the slices keep
  running. `told_by_the_living`: the memory of a site dies with the last living body that
  saw it open. `schedule_given`: upper reference.

## Tuning record

All on seeds below 1000. The hand-rule arms each got the same 16 settings of the law (the
inventor's first, then 15 random draws from the space in `tune.py`), on the same three seeds
of eight worlds. The crowd arms got 16 settings on two seeds of eight worlds for each crowd
size; `best_fixed` got 16 (count, setting) pairs **for each** crowd size, while `budding` had to
find one setting for all three. The scripts were searched exhaustively (8 and 16 settings).
The best mean won. The chosen values are in `settings.py`.

| arm | inventor's setting | best | second | worst | CPU s |
|---|---|---|---|---|---|
| `full` | 0.532 | 0.656 | 0.633 | 0.490 | 68 |
| `frozen_others` | 0.447 | 0.477 | 0.476 | 0.424 | 66 |
| `otherworld` | 0.453 | 0.463 | 0.462 | 0.416 | 60 |
| `uncoupled` | 0.450 | 0.468 | 0.468 | 0.418 | 49 |
| `one_self` | 0.456 | 0.468 | 0.467 | 0.416 | 28 |
| `reshuffled` | 0.474 | 0.479 | 0.474 | 0.387 | 50 |
| `never_descends` | 0.303 | 0.477 | 0.395 | 0.034 | 43 |
| `thin_6` | 0.471 | 0.584 | 0.565 | 0.417 | 46 |
| `thick_18` | 0.577 | 0.649 | 0.645 | 0.544 | 47 |
| `script_known` |  | 0.662 | 0.662 | 0.285 | 9 |
| `hand` | 0.587 | 0.620 | 0.611 | 0.509 | 45 |
| `script_hidden` |  | 0.650 | 0.634 | 0.280 | 29 |
| `fixed_6` | 0.372 | 0.443 | 0.436 | 0.000 | 32 |
| `fixed_12` | 0.473 | 0.744 | 0.722 | 0.000 | 49 |
| `fixed_20` | 0.535 | 0.920 | 0.893 | 0.518 | 50 |
| `two_selves` | 0.596 | 0.651 | 0.636 | 0.453 | 128 |
| `budding` | 0.638 | 0.699 | 0.683 | 0.592 | 344 |
| `place` | 0.526 | 0.565 | 0.548 | 0.448 | 108 |
| `told_by_the_living` | 0.532 | 0.549 | 0.541 | 0.439 | 130 |

Several winners use the lowest temperature in the space, so it may not have been low enough.

**Learned arms.** Two rounds of four short trainings each (400 ticks in 4 worlds), scored on
the same 24 worlds as `hand`, which has 0.620 there.

| round | tissue | score | flat automaton | score |
|---|---|---|---|---|
| 1 | step 1e-3, harvest only | 0.625 | step 1e-3, harvest only | 0.000 |
| 1 | step 1e-3, imagined harvest too | 0.625 | step 1e-3, taught for half | 0.000 |
| 1 | step 3e-3, harvest only | 0.616 | step 3e-3, harvest only | 0.000 |
| 1 | step 3e-3, imagined harvest too | 0.639 | step 3e-3, taught for half | 0.000 |
| 2 | step 1e-2, harvest only | 0.596 | step 3e-3, taught throughout, window 2 | 0.044 |
| 2 | step 1e-2, imagined harvest too | 0.603 | step 1e-2, taught throughout, window 2 | 0.109 |
| 2 | step 3e-3, imagined too, window 5 | 0.614 | step 1e-2, taught throughout, window 1 | 0.182 |
| 2 | **step 3e-3, harvest only, window 20** | 0.641 | step 1e-2, taught for 3/4, window 2 | 0.083 |
| extra | | | **step 1e-2, window 1, teacher moves bodies in half the worlds** | 0.253 |
| extra | | | step 2e-2, the same | 0.210 |

A flat automaton trained on harvest alone never finds a quorum, so it never sees a gradient
worth following. That says little about the time axis, so I gave it more than the tissue had: a
teacher (the tuned hand-written tissue, copied move by move), two extra trials, and half again as
many training ticks in the final runs. The final trainings were two independent replicates per
arm, 2400 ticks for the tissue and 3600 for the flat automaton, about equal in CPU time. Full
seeds alternate between the two replicates.

On the same 24 worlds the final weights score 0.610 and 0.611 (tissue), and 0.327 and 0.332
(flat). The harvest of the tissue's training worlds shows no trend after the first few
episodes. The flat automaton's own worlds climbed from 0.00 to about 0.28 by tick 1900 and then
stayed between 0.20 and 0.29 (replicate 0).

(The result section is written after the full run.)
