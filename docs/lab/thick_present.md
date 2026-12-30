# Thick Present (Prezentul Gros)

**Question.** Can bodies coordinate because their futures touch before they do?

**Verdict:** killed. Coordination through touching futures works and is large (+0.17 to
+0.19 over every cut). But training did not improve the hand-written rule, two scripted teams
still do better, and the memory of a place was worth less than the margin fixed in advance.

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
episodes. The flat automaton's own worlds climbed from 0.01 to about 0.3 by tick 1440 and then
stayed between 0.21 and 0.31 (replicate 0).

## Result

Full scale, run once: 16 seeds (1000 to 1015) of 8 worlds, 20.8 CPU minutes, about 6 more than
the plan's target. No setting was changed afterwards. Intervals are 95%, paired by seed.

| claim | needed | gain | interval | status |
|---|---|---|---|---|
| K1 others frozen at present positions | 0.05 | 0.175 | [0.161, 0.189] | supported |
| K1 others from another world | 0.05 | 0.194 | [0.180, 0.209] | supported |
| K1 uncoupled | 0.05 | 0.193 | [0.180, 0.206] | supported |
| K2 one self | 0.05 | 0.198 | [0.187, 0.208] | supported |
| K2 reshuffled strands | 0.05 | 0.183 | [0.174, 0.193] | supported |
| K3 horizon 12 over 6 at equal compute | 0.05 | 0.097 | [0.081, 0.112] | supported |
| K4 budding against the best fixed number | -0.05 | 0.005 | [-0.004, 0.014] | supported |
| K5 learned tissue against flat automaton | 0.03 | 0.310 | [0.286, 0.334] | supported, but see below |
| K6 learned tissue against the hand rule | 0.05 | 0.006 | [-0.010, 0.022] | **refuted** |
| K7 learned tissue against the global script | 0.00 | -0.041 | [-0.057, -0.026] | **refuted** |
| K8 place memory against wiped memory | 0.05 | 0.032 | [0.016, 0.048] | **refuted** |

| world | arm | harvest | arm | harvest |
|---|---|---|---|---|
| known | `full` | 0.622 | `script_known` | 0.640 |
| | `thick_18` | 0.616 | `thin_6` | 0.525 |
| | `frozen_others` | 0.447 | `never_descends` | 0.445 |
| | `reshuffled` | 0.438 | `uncoupled` | 0.429 |
| | `otherworld` | 0.427 | `one_self` | 0.424 |
| crowds, mean | `budding` | 0.641 | `best_fixed` | 0.630 |
| | `two_selves` | 0.574 | | |
| hidden | `learned` | 0.580 | `hand` | 0.574 |
| | `script_hidden` | 0.622 | `script_oracle` | 0.640 |
| | `learned_frozen` | 0.421 | `flat` | 0.271 |
| places | `place` | 0.490 | `told_by_the_living` | 0.502 |
| | `place_wiped` | 0.458 | `place_amnesia` | 0.269 |
| | `schedule_given` | 0.594 | | |

The verdict is **killed**, by the inventor's own tests K6, K7 and K8.

### What was killed

- **It is a planner, not a learner (K6).** Training by backpropagation through the tissue did not
  improve the hand rule. More training did not help either: short trials scored up to 0.641
  on tuning worlds and the six times longer final runs 0.61, where the hand rule has 0.62.
- **It has no practical case in this world (K7).** Two scripted teams that share everything they
  know, and send spare bodies to read signs, do better. The hand rule loses to them too, by
  0.048 [0.032, 0.063], and by 0.019 [0.008, 0.029] when the schedule is known.
- **"Institution" goes (K8).** The slow memory of a place is worth something, but less than the
  margin, because the wiped memory comes back: the trace is still there, so one witnessed
  opening rewrites it. A memory that dies with the last living witness did as well as one that
  belongs to the place (difference -0.011 [-0.029, 0.006]), so outliving everybody was not what
  mattered. Clearing trace and dream as well costs 0.221 [0.197, 0.246], but that is the loss of
  the short-term future column, not of the slow memory.

### What held

- **Coordination through imagined occupancy is real and large.** Every way of cutting the contact,
  each with its own tuning, fell to the level of one undivided herd. Cutting it in the trained
  tissue costs 0.159 [0.139, 0.180].
- **The plan must descend.** Without the shift, harvest falls by 0.176 [0.160, 0.192]. This is the
  cleaner evidence for the time axis. More thickness than 12 slices gains nothing at equal
  compute.
- **Budding keeps up with the best fixed number at every crowd size,** starting from one self and
  with one setting for all sizes. One fixed number for all sizes is worse by 0.066 [0.055,
  0.078], but all of that comes from crowds of 20.

The comparisons in these two lists that are not in the claims table were computed after the run.

## What this does not show

- **K5 is weaker than its number.** The flat automaton had to discover the whole behaviour and
  reached 0.27; the tissue starts with the answer built in. The result says that a network of
  this size and training cannot replace the tissue. It does not say that a larger or longer
  trained one could not. Its curve had flattened by the end, but 3600 ticks is little training.
- **K4 is about income, not about the number.** With 6 bodies the best fixed number was one self
  and budding kept two. With 20 it sat at four, which is all the slots there are, where the
  best fixed number was three. With 12, the "best" fixed number, chosen on tuning worlds,
  did worse on held-out worlds than two selves.
- The learned rule was tested only as a correction to the hand rule, with two strands, one
  architecture and about ten CPU minutes a replicate. A failure to learn is not proof that
  nothing can be learned.
- One family of worlds, one grid size, one quorum, one shared payoff. No conflict of interest,
  no lying, no obstacles.
- In every world the scripts and the tissue know the quorum. In the known world the tissue is
  also given the schedule at the site cells, as the inventor had it.
- Fixed counts of four strands of three bodies were the best tuned setting for 12 bodies. The K1 to
  K3 and K5 to K7 arms all use two strands, as in the design, so the tissue may have been
  judged somewhat below its best.

## Independent review

By a second agent that did not build the experiment. Controls and changed worlds are in
`review.py`, their tests in `tests/lab/test_thick_present_review.py`. `claims.json` and
`result.json` are untouched. Everything was tuned on seeds 0 to 2 and measured on seeds from 5000.

**The verdict "killed" stands.** The reading of K1 above does not: futures that touch are not
*needed* for coordination in this world. A fixed division of the sites does almost as well.

**Order of events.** `claims.json` was committed in df636fd at 16:54 and `result.json` in d4e52ff
at 17:33. No code changed between them, only this document. Git cannot show whether an earlier
full run was made and thrown away.

**Reproduction** (`run()`, seeds 5000 to 5007). All eleven claims get the same status.

| claim | gain | interval | claim | gain | interval |
|---|---|---|---|---|---|
| K1 frozen | 0.188 | [0.161, 0.215] | K4 | 0.008 | [-0.008, 0.025] |
| K1 other world | 0.207 | [0.178, 0.237] | K5 | 0.325 | [0.301, 0.349] |
| K1 uncoupled | 0.203 | [0.174, 0.232] | K6 | -0.004 | [-0.023, 0.014] |
| K2 one self | 0.205 | [0.175, 0.235] | K7 | -0.033 | [-0.048, -0.017] |
| K2 reshuffled | 0.174 | [0.148, 0.200] | K8 | 0.015 | [-0.008, 0.037] |
| K3 | 0.103 | [0.086, 0.121] | | | |

### Stronger controls (seeds 5000 to 5015 unless noted)

| known schedule | harvest | hidden schedule | harvest |
|---|---|---|---|
| `planner` | 0.689 | `planner` | 0.666 |
| `full` | 0.637 | `script_hidden` | 0.626 |
| `split_sites` | 0.621 | `hand` | 0.602 |
| `one_claim` (8 seeds) | 0.578 | `learned` | 0.597 |
| `uncoupled` | 0.435 | `split_sites` (8 seeds) | 0.579 |

- **`split_sites`** is the uncoupled tissue in which each strand owns a fixed, compact half of the
  sites from the first tick. Nothing is communicated or observed about the other strand. Same 16
  settings, same worlds. `full` beats it by only 0.016 [0.004, 0.027], and it beats `uncoupled` by
  0.186 [0.175, 0.197]. So about nine tenths of the K1 gain is what any rule that keeps the two
  strands apart would bring. The K1 controls all lack such a rule.
- **`planner`** (6 settings) looks at every subset of the known openings each tick and forms teams
  as needed, with the view of the scripts. It beats `full` by 0.052 [0.044, 0.061] and `learned`
  by 0.068 [0.058, 0.079]. K7 is lost by more than the builder's script showed.
- Four strands instead of two do not rescue the tissue: 0.613 known, 0.563 hidden (8 seeds).

### Changed worlds (seeds 5000 to 5007, every arm tuned again in each world)

| world | `full` | others frozen | uncoupled | `split_sites` | script | `planner` |
|---|---|---|---|---|---|---|
| each move fails with chance 0.2 | 0.274 | 0.333 | 0.322 | 0.305 | 0.447 | 0.542 |
| the same, tissue told about the slips | 0.498 | 0.397 | 0.385 | | | |
| quorum 7, more than one strand has | 0.369 | 0.355 | 0.352 | | 0.383 | 0.399 |
| halves of the sites open in turns of 20 ticks | 0.866 | 0.675 | 0.679 | 0.652 | 0.898 | 0.918 |

- With slips the tissue does not know about, contact *hurts*: -0.059 [-0.086, -0.031] against
  frozen. If its law of motion includes the slips the effect returns, 0.101 [0.071, 0.130]. The
  imagined future must obey the real physics.
- With a quorum of 7 the effect falls below the margin (0.014 [-0.004, 0.032] against frozen), and
  one undivided self does as well as two (difference 0.002). K1 and K2 need a crowd that can be
  cut into self-sufficient halves, which 12 bodies and a quorum of 5 provide.
- When activity moves between regions, a fixed division fails and contact is worth 0.214 [0.176,
  0.252] over it. This is the case for the mechanism. The script and the planner still win.

### Is a bug behind the negative results?

None was found.

- **K6.** Gradients through the tuned law (temperature 0.005) explode: norms up to 393 before
  clipping, against about 10 at temperature 0.02. That is a real weakness of the training, but
  removing it does not help. Four short trainings at 0.02 and 0.04 score 0.594 to 0.614 with the
  law they trained with and 0.611 to 0.633 with the tuned law, on tuning worlds where the hand rule
  has 0.620. There was something to learn: the planner is 0.064 above the hand rule. 64 more
  settings of the hand rule, over a wider space, reach 0.608 against 0.602, so its constants are
  close to exhausted. A long training at a soft temperature was not tried.
- **K8.** The memory is indexed correctly. The wipe is weak, as the builder says. Clearing the
  trace with the memory, and leaving what was already imagined, costs 0.155 +- 0.027 (16 seeds),
  against 0.020 +- 0.017 for the memory alone. State held at a place matters; the slow part of it
  is nearly redundant while people keep visiting. Relearning also needs the trace, so the larger
  number is not the value of the memory alone.
- **`uncoupled`** also ignores its own imagined mass (`cohesion`), so it loses slightly more than
  contact. `otherworld` keeps that part and scores the same.

### Prior work the inventor missed

Bhat, Yazicioglu and Aksaray, *Distributed Planning for Serving Cooperative Tasks with Time
Windows: A Game Theoretic Approach* (2021, [arXiv 2107.08540](https://arxiv.org/abs/2107.08540)),
is closer than anything listed below. Tasks need enough robots at a place within a time window,
each robot plans a trajectory in space and time, is paid its marginal contribution, and revises by
noisy best response. That is the game the tissue plays: the difference reward, the softmax and the
random subset of strands that revise. They also show that such games can have arbitrarily poor
equilibria. Delegate multi-agent systems (Holvoet and Valckenaers; Claes, Holvoet and Weyns, IEEE
T-ITS 2011) and the anticipatory stigmergy of Ito and others (2012) already coordinate through
intentions left in the environment; for these only abstracts and search summaries were read. What
remains is the implementation: plans as mass densities on one local lattice whose slices descend
into the present, and budding of plans.

### What can be claimed

Two plans that see each other's imagined mass divide openings as well as a good fixed division of
territory, and much better when activity moves, provided the crowd can be split and the imagined
motion is honest. It is a local planner, about 0.05 below a central one. It did not learn, and its
slow place memory added little.

The runs for K6, K8 and the 16 seed comparisons used throwaway scripts. The rest is
`python -m kronos_lab.experiments.thick_present.review known:planner slip:told_full ...`

## Closest prior work

From the inventor's search, which could read summaries only. I did not repeat it. The review
above found a closer paper.

- Gaussian belief propagation for multi-robot planning (Patwardhan, Murai, Davison,
  arXiv 2203.11618): local messages over a forward time window among declared robots. Nearest in
  algorithm.
- Intention sharing in multi-agent RL (Kim, Park, Sung, ICLR 2021): sharing imagined
  trajectories helps. There it is a message, here it is co-occupied cells.
- The credit rule V(others + me) - V(others) is the difference reward of Wolpert and Tumer.
- With one strand and no learning, the tissue is a receding-horizon mean-field planner. After
  this result that description fits the whole mechanism well, with several coupled plans.

## Reproduce

    python -m kronos_lab.experiments.thick_present.tune            # about an hour of CPU
    python -m kronos_lab.experiments.thick_present.train tissue 0  # and 1, and flat 0 and 1
    python -m kronos_lab full thick_present

Tuning and training took about 100 CPU minutes on a shared machine. `tune.py` holds the second
round of learned trials; the first round and the two extra trials are only in the table above.

