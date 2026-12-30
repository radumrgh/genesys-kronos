# Kronos Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:test-driven-development inside each task. Tasks are independent: each has its own package, branch and worktree, so they run in parallel, each followed by an independent adversarial review.

**Goal:** Implement every invented architecture as an isolated experiment with a kill test fixed in advance, so that only ideas that beat strong simple controls enter the Kronos core.

**Architecture:** `kronos_lab/core.py` holds the contract: arms, claims with thresholds, frozen claims, held-out seeds, and a computed verdict. Each idea is one package under `kronos_lab/experiments/`. Nothing in the lab imports another experiment or `village_sim`.

**Tech Stack:** Python 3.11+, NumPy, SciPy, PyTorch (CPU), pytest.

**Spec:** the inventor's design, saved per idea as `docs/lab/<key>.md`; evidence for why this is needed is the project audit (no module of the old stack could show an effect against a simple controller).

## Global Constraints

- One idea, one package. No idea may depend on another. Combining ideas is a later decision, made only among survivors.
- No LLM anywhere in agent cognition.
- Core claim testable on a 4-core CPU without a GPU: a full run stays within about 15 CPU minutes on one thread.
- Tuning uses seeds below 1000. The full run uses seeds 1000 and up, and is run once.
- Claims are frozen and committed before the full run. A negative result is committed like a positive one.
- Every experiment has: the full mechanism, each load-bearing part ablated, the strongest simple control with equal information, and an oracle or upper bound where one exists.
- Every radical element changes a computation. Metaphors go in the title, not in the claims.

## Review Focus

- A control that was tuned less than the mechanism: both get the same tuning budget, recorded in the design document.
- An arm that sees information the others lack: a test asserts that all arms get the same world and observations for a seed.
- A world that rewards the mechanism by construction: the review builds one world variation the author did not consider.
- A result that depends on one lucky seed: verdicts use paired intervals over at least 16 seeds.
- A silent failure that looks like a negative result: each mechanism has a test showing that it works in a case with a known answer.

## Task 0: the contract

**Files:** `kronos_lab/core.py`, `kronos_lab/__main__.py`, `tests/lab/test_core.py`

**Produces:** `Claim(name, metric, contender, opponent, min_gain, higher_is_better=True)`; `Experiment(key, title, question, arms, claims, run, full_seeds=16)` with `run(arm: str, seed: int, scale: str) -> Mapping[str, float]`; `judge`, `freeze`, `run_experiment`, `format_report`; CLI `python -m kronos_lab list|smoke|freeze|full KEY`.

- [x] Tests: a gain below its threshold is refuted, a noisy gain is undecided, one refuted claim kills the idea, a full run without frozen claims fails, a moved threshold is caught, tuning seeds never reach a full run, NaN is an error.

## Tasks 1 to 8: one idea each

| Task | Package | Idea | Question |
|---|---|---|---|
| 1 | `farkas` | A sentence is a constraint on the listener's function; inconsistency leaves a checkable proof | Can minds with different brains convict a set of lies? |
| 2 | `zestrea` | The learning rule lives outside bodies and is written by the dead | Can culture transmit how to learn when what was learned is useless? |
| 3 | `shared_fate` | A self is an erasure code over cells that die together | Can a village keep knowledge that no head holds? |
| 4 | `thick_present` | Imagined time is a physical axis of the world's own tissue | Can bodies coordinate because their futures touch first? |
| 5 | `known_lie` | Synchronised noise measures the group's own gullibility | Can a group tell evidence from its own echo? |
| 6 | `mortmain` | The society is the network and its dead are the training data | Can a civilisation learn what no individual can live to learn? |
| 7 | `case_law` | A culture inherits disputed cases, not code or weights, and rebuilds its programs from them | Can skills survive when no one can read anyone else's program? |
| 8 | `mythos` | Strange facts are told as ordinary stories that the shared memory pulls back to itself | Can the bias that destroys rare knowledge protect it? |

**Files for each task:**
- Create: `kronos_lab/experiments/<key>/__init__.py` (exposes `EXPERIMENT`), `world.py`, `mechanism.py`, `controls.py`, `claims.json` (by `freeze`), `result.json` (by `full`)
- Create: `docs/lab/<key>.md`: idea, mechanism as built, tuning record, result, what it does not show, closest prior work
- Test: `tests/lab/test_<key>.py`

**Consumes:** Task 0's interface, unchanged.

- [ ] **Step 1:** failing test that the same seed gives every arm the same world.
- [ ] **Step 2:** failing test that the mechanism solves a tiny case whose answer is known exactly.
- [ ] **Step 3:** implement world and mechanism until both pass; commit.
- [ ] **Step 4:** failing test that each ablation really removes its part (its output changes, or the part is never called); implement the controls; commit.
- [ ] **Step 5:** tune every arm with the same budget on seeds below 1000; record it in the design document.
- [ ] **Step 6:** set thresholds from the inventor's kill test, never below them without a written reason; `freeze`; commit `claims.json`.
- [ ] **Step 7:** `full`, once; commit `result.json` whatever it says.
- [ ] **Step 8:** the fast tests of the experiment finish in under 10 seconds.

## Task 9: gate

- [ ] Independent review of each task: reproduce on other seeds, add a stronger control, vary the world.
- [ ] Only ideas with verdict `survived` and a review that agrees are candidates for the core. The choice and the design of the core come next, in their own document.
