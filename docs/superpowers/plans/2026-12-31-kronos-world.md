# Kronos World Implementation Plan

**Goal:** Build the new core on the Craft world, and learn early whether its central question can be asked.

**Spec:** [docs/world/DESIGN.md](../../world/DESIGN.md). The frozen prototype in `docs/world/prototype/` is the
reference for every number.

**Decided:** the owner chose Craft and gave the word to build (2026-12-31). The world measures what people know, not
whether it keeps them alive; the plenty of food is worked on next to it. The old village stays unchanged for comparison.

## Global constraints

- `kronos_world` imports nothing from `village_sim/cognition`, and `village_sim` is not edited.
- With the same seed the new world and every ported rival give the prototype's food to the last digit. For this the
  random streams stay as they are in the prototype. Splitting them by cause would void the recorded results for little gain.
- Rejected parts (distance, constitutions, rotting stores) are not carried over.
- No language model in any mind. No quantity a person could not see reaches a mind that counts as a rival.
- Claims are frozen in git before a full run; tuning and full runs never share seeds.
- Every comparison names the strongest simple rival and is paired by seed.

## Part A: the core (`work/core`)

| File | Responsibility |
|---|---|
| `kronos_world/physics.py` | `Config`, `Physics`, `best_recipe` |
| `kronos_world/valley.py` | `Valley.step(kind, arg, note) -> (news, born)`; the only place that adds or removes people |
| `kronos_world/eyes.py` | `Eyes`: a list of what may be seen; anything else raises |
| `kronos_world/minds.py` | the contract: `Mind` (whole village) and `PersonalMind` (one object per person, given only that person's news and own random stream; `inherit(parent)` says what passes at birth, `testament()` what is left at death) |
| `kronos_world/rivals.py` | rule, alone, imitator, copy-the-richest, tablets, watching, watching and tablets, shared table, shared net, net ensemble; each marked `legal` or not |
| `kronos_world/reference.py` | random, oracle, told the principles |
| `kronos_world/run.py` | `run(arm, seed, ...)`, normalised score, opening score, waste and hunger, save and resume, fingerprint |
| `kronos_world/__main__.py` | `list`, `run`, `compare`, `gates` |
| `kronos_lab/craft.py` | seeds mapped with `stable_seed("craft", key, seed)`; the rivals added to an experiment by default |

Done when: equality with the prototype holds on three seeds for every arm; a hidden fact cannot be read through `Eyes`;
a run saved half way and resumed in another process ends with the same fingerprint; the gates on 12 unused seeds agree
with section 8 and section 16 of the spec.

## Part B: can the principles be learned? (`work/lab-principles`)

Experiment 1 of the spec, offline on recorded pots, through the frozen prototype. Kill rule as in section 12. Learners
prepared on other valleys (as instinct is) are allowed only as a separately named arm.

## Part C: food that matters (`work/growth`)

Room for the population to grow and pits that get crowded. A change is accepted only if G1-G3 hold, and in a watching
village hunger or crowding decides who lives and who has children. Exploration only: the core does not wait for it.

## Then

A fresh reviewer attacks each part. The first new mind is chosen from what Part B shows: beliefs left by the dead
against a library read by blending, with every rival of section 9.
