# Proto-AGI 8/10 Plan

## Objective

Raise the project from a promising cognitive village simulation to a credible `8/10` proto-AGI demo.

In practice, this means:

- agents learn from experience in ways that visibly change later behavior
- learned rules are reused across contexts instead of staying local or dormant
- curiosity produces useful knowledge more often than noise
- planning is more stable and less twitchy
- social trust meaningfully affects which information spreads and which rules survive
- long benchmarks show repeatable gains, not just anecdotal improvements

## Honest Baseline

Current runtime evidence from a 200-tick run shows the architecture exists, but the higher-level learning stack is still mostly inactive:

- `survival_rate = 0.75`
- `belief_influenced_actions = 361`
- `rule_influenced_actions = 0`
- `active_rules = 0`
- `direct_experience_rules_created = 0`
- `temporal_rules_created = 0`
- `context_sensitive_decision_rate = 0.0`
- `investigations_confirmed = 6`
- `false_alarms = 173`
- `goal_changes = 1841`
- `total_actions = 3761`

Interpretation:

- beliefs already affect behavior sometimes
- rules, transfer, and context-sensitive adaptation are effectively not showing up
- curiosity is noisy
- planning still has too much churn

## Definition Of 8/10

We will consider the system to be at `8/10` only if it passes the following thresholds in repeated benchmark runs:

- `500` ticks minimum per run
- `5` seeds minimum per scenario
- `3-4` benchmark scenarios with different failure modes
- `survival_rate >= 0.90`
- `rule_influenced_actions >= 15%` of total actions
- `active_rules >= 12`
- `direct_experience_rules_created >= 20`
- `context_sensitive_decision_rate >= 0.25`
- `curiosity_precision >= 0.25`
- `goal_churn_rate <= 0.20`
- no major regressions in existing simulation tests

Where:

- `curiosity_precision = investigations_confirmed / max(1, investigations_confirmed + false_alarms)`
- `goal_churn_rate = goal_changes / max(1, total_actions)`

## Non-Goals

This plan does not aim to:

- claim true AGI
- add flashy features that do not move runtime intelligence metrics
- hide weak metrics behind short demo runs
- integrate an LLM just to simulate intelligence cosmetically

## Workstreams

The roadmap is split into six workstreams, executed in order.

### 1. Telemetry And Benchmarking

Goal: make progress measurable and hard to fake.

Primary files:

- `village_sim/simulation/metrics.py`
- `run_benchmark.py`
- `tests/`
- `data/benchmarks/`

Deliverables:

- add `goal_churn_rate`
- add `curiosity_precision`
- add `rule_reuse_rate`
- add `memory_recall_hit_rate`
- add `plan_completion_rate`
- replace the current ultra-short benchmark with `200`, `500`, and `1000` tick runs
- add scenario summaries that compare seeds and show confidence bands

Exit criteria:

- every benchmark run emits a single comparable scorecard
- we can tell in one glance whether learning is active or dormant

### 2. Rule Induction That Actually Generalizes

Goal: generate more rules from experience, not just from a few hardcoded templates.

Primary files:

- `village_sim/cognition/rule_induction.py`
- `village_sim/cognition/rule_engine.py`
- `village_sim/memory/store.py`

Problems to solve:

- rule induction is currently too narrow
- most learned rules never become active runtime guidance
- there is little specialization or reuse

Deliverables:

- move from a few action-specific templates to a generic `preconditions -> action -> outcome` extractor
- track support, contradiction, specificity, and reuse counts per rule
- promote rules gradually from `candidate` to `active`
- downgrade or retire rules when contradicted
- support temporal/contextual qualifiers such as time of day, location kind, scarcity, trust level, and social role

Exit criteria:

- rules are created in long runs
- active rule count becomes consistently non-zero
- some later actions can be traced to learned rules

### 3. Curiosity With Signal Instead Of Noise

Goal: make investigation decisions selective, cheap, and worthwhile.

Primary files:

- `village_sim/cognition/curiosity.py`
- `village_sim/cognition/meta_learning.py`
- `village_sim/simulation/engine.py`

Problems to solve:

- too many false alarms
- repeated investigation of low-value questions
- weak coupling between curiosity outcomes and future policy

Deliverables:

- score hypotheses by expected information gain
- penalize repeated failed investigations
- suppress curiosity when evidence is already strong
- let meta-learning reduce curiosity for unproductive patterns
- prioritize unknowns that affect survival, social trust, or scarce resources

Exit criteria:

- curiosity precision rises significantly
- investigation volume drops while confirmed findings rise

### 4. Planner Stability And Goal Commitment

Goal: reduce thrash and make agents pursue plans long enough to matter.

Primary files:

- `village_sim/cognition/planner.py`
- `village_sim/cognition/working_memory.py`
- `village_sim/simulation/pipeline.py`

Problems to solve:

- too many goal switches
- insufficient commitment to partially completed plans
- reactive impulses can drown strategic behavior

Deliverables:

- add goal commitment windows
- add cooldowns after goal abandonment
- distinguish reactive, tactical, and strategic goals
- reward plan completion and penalize interrupted plans
- keep subtasks alive in working memory until satisfied or invalidated

Exit criteria:

- goal churn rate falls below `0.25`, then below `0.20`
- agents visibly complete more multi-step plans

### 5. Social Transfer, Trust, And Knowledge Filtering

Goal: make social cognition a real part of learning.

Primary files:

- `village_sim/simulation/engine.py`
- `village_sim/memory/store.py`
- trust and source-audit related modules

Problems to solve:

- social information may circulate, but it does not yet produce strong downstream learning effects
- source reliability is not strongly shaping rule adoption

Deliverables:

- link trust scores to belief acceptance and rule adoption
- track source provenance for learned beliefs and rules
- let unreliable informants degrade transfer quality over time
- allow reliable agents to accelerate learning spread
- incorporate social source confidence into planner scoring

Exit criteria:

- deceptive-source scenarios show adaptation over time
- trustworthy sources cause faster convergence than noisy sources

### 6. Graduation Suite And Regression Gates

Goal: stop shipping intelligence claims without evidence.

Primary files:

- `tests/`
- benchmark runner and summaries
- CI or local quality scripts

Deliverables:

- add long-run regression scenarios:
  - scarcity
  - deceptive informant
  - resource shift
  - population shock
- define hard minimum thresholds for each scenario
- fail the suite when learning metrics fall back to zero

Exit criteria:

- the project can defend the `8/10` claim with repeatable benchmark data

## Sprint Plan

### Sprint 1: Measurement First

Target duration: 3-5 days

- expand metrics
- replace tiny benchmark runs
- add benchmark summary script
- establish baseline dashboards

Success condition:

- we can measure every later improvement cleanly

### Sprint 2: Rule Creation

Target duration: 5-7 days

- generalize rule induction
- add promotion and retirement logic
- persist richer rule metadata

Success condition:

- active rules appear in long runs

### Sprint 3: Rule Usage

Target duration: 4-6 days

- inject learned rules more strongly into action scoring
- expose why a rule changed a decision
- measure rule-influenced actions directly

Success condition:

- `rule_influenced_actions` leaves zero and becomes meaningful

### Sprint 4: Curiosity Repair

Target duration: 4-6 days

- prioritize valuable hypotheses
- suppress repeated noise
- connect outcomes back into policy adjustment

Success condition:

- curiosity precision improves sharply

### Sprint 5: Planner Repair

Target duration: 4-6 days

- add commitment windows
- stabilize subtask execution
- reduce plan abandonment

Success condition:

- goal churn rate drops and multi-step behavior improves

### Sprint 6: Social Learning

Target duration: 4-6 days

- connect trust to learning transfer
- make source quality shape knowledge spread

Success condition:

- social benchmark scenarios diverge in measurable ways

### Sprint 7: Graduation

Target duration: 3-5 days

- run all scenarios across all seeds
- fix regressions
- freeze thresholds

Success condition:

- scorecard meets the 8/10 thresholds repeatedly

## Recommended Execution Order

Do these first:

1. telemetry and benchmark overhaul
2. generalized rule induction
3. stronger rule usage in action selection
4. curiosity precision fixes
5. planner stability
6. social transfer
7. graduation suite

Do not prioritize these yet:

- new fantasy features
- more world content
- UI polish
- narrative flavor systems
- external AI integration

These may be nice later, but they do not move the core intelligence score enough.

## Risks

- metric gaming: improving scores without improving behavior
- overfitting to a benchmark scenario
- adding complexity faster than observability
- making planning more stable but too rigid
- making curiosity more precise but too timid

Mitigations:

- use multiple scenarios
- compare across multiple seeds
- inspect qualitative traces as well as aggregate metrics
- keep thresholds tied to runtime outcomes, not internal counters alone

## First Concrete Tasks

The best next implementation batch is:

1. extend `metrics.py` with churn and curiosity precision
2. upgrade `run_benchmark.py` to long-run scenarios
3. refactor `rule_induction.py` toward generic event-pattern extraction
4. strengthen `rule_engine.py` action score influence
5. add regression tests for non-zero rule learning and reduced curiosity noise

## Done Criteria

This plan is complete only when:

- benchmark runs are long enough to be meaningful
- learned rules are visible in runtime behavior
- curiosity is net-useful
- planning is materially more stable
- social trust affects learning outcomes
- the project can defend an `8/10` proto-AGI claim with data
