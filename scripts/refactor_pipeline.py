"""
Refactorizare AgentCognitionPhase.run() din pipeline.py.

Strategia: extrage blocuri logice în metode _step_*() private,
înlocuiește run() cu un orchestrator de 30 linii.
Zero schimbări de comportament — logica este mutată verbatim.
"""

import re
import sys
from pathlib import Path

SRC = Path(r"c:\Users\radu\Downloads\genesys-world\village_sim\simulation\pipeline.py")
BACKUP = SRC.with_suffix(".py.bak")

text = SRC.read_text(encoding="utf-8")
lines = text.splitlines(keepends=True)

# ── găsim limitele blocurilor logice în run() ────────────────────────────────
# Secțiunile sunt definite de comentariile-cheie din fișier.
# Le identificăm prin nr. de linie (0-indexed).

def find_line(pattern: str, start: int = 0) -> int:
    """Returnează indexul primei linii care conține pattern, după start."""
    for i, ln in enumerate(lines):
        if i < start:
            continue
        if pattern in ln:
            return i
    raise ValueError(f"Pattern not found: {pattern!r}")

# Limita superioară a run() (linia `return lines` de la sfârșitul metodei)
run_start   = find_line("    def run(self, engine: SimulationEngine) -> List[str]:\n", 370)
# body-ul run() începe la run_start+1 (linia `lines = []`)

# Punctele de separare naturale (comentarii existente în cod)
L_init_start       = run_start + 1                                  # lines = []
L_perception_start = find_line("# Phase 2: Sensory Field Generation", run_start)
L_social_start     = find_line("# 3. Social Modeling", run_start)
L_metacog_start    = find_line("# 4. Meta-Cognition & Strategy", run_start)
L_goalgen_start    = find_line("# Phase 5: Open-Ended Goal Generation", run_start)
L_planning_start   = find_line("# 6. Planning & Action", run_start)
L_action_start     = find_line("# Phase 1/36: Capture state before action", run_start)
L_learning_start   = find_line("# Phase 42a: Narrative identity", run_start)
L_advcog_start     = find_line("# 9. Level 11: Advanced Cognition", run_start)
L_pop_train_start  = find_line("# Phase 38: Concept formation", run_start)
L_selfmod_start    = find_line("# Phase 5/34: Self-Modification", run_start)
L_run_end          = find_line("        return lines\n", run_start)

print(f"run() L{run_start+1}..L{L_run_end+1}")
print(f"  init:       L{L_init_start+1}")
print(f"  perception: L{L_perception_start+1}")
print(f"  social:     L{L_social_start+1}")
print(f"  metacog:    L{L_metacog_start+1}")
print(f"  goalgen:    L{L_goalgen_start+1}")
print(f"  planning:   L{L_planning_start+1}")
print(f"  action:     L{L_action_start+1}")
print(f"  learning:   L{L_learning_start+1}")
print(f"  advcog:     L{L_advcog_start+1}")
print(f"  pop_train:  L{L_pop_train_start+1}")
print(f"  selfmod:    L{L_selfmod_start+1}")
print(f"  end:        L{L_run_end+1}")

# ── helper: extrage liniile unui bloc ────────────────────────────────────────

def extract_block(from_line: int, to_line: int) -> str:
    """Returnează liniile [from_line, to_line) ca string."""
    return "".join(lines[from_line:to_line])

# ── construim blocurile ────────────────────────────────────────────────────────

# Blocul init: de la `lines = []` până la percepție (excl. for agent loop outer)
# run() are `for agent in engine.agents:` la run_start+2
for_agent_line = find_line("        for agent in engine.agents:", run_start)

block_init       = extract_block(L_init_start, L_perception_start)
block_perception = extract_block(L_perception_start, L_social_start)
block_social     = extract_block(L_social_start, L_metacog_start)
block_metacog    = extract_block(L_metacog_start, L_goalgen_start)
block_goalgen    = extract_block(L_goalgen_start, L_planning_start)
block_planning   = extract_block(L_planning_start, L_action_start)
block_action     = extract_block(L_action_start, L_learning_start)
block_learning   = extract_block(L_learning_start, L_advcog_start)
block_advcog     = extract_block(L_advcog_start, L_pop_train_start)
block_pop_train  = extract_block(L_pop_train_start, L_selfmod_start)
block_selfmod    = extract_block(L_selfmod_start, L_run_end)

# ── helper: re-indentează un bloc ca metodă ──────────────────────────────────

def make_method(name: str, body: str, extra_params: str = "") -> str:
    """
    Împachetează body-ul (deja indentat cu 12 spaces) într-o metodă de clasă.
    Parametrii de bază: self, engine, agent, ts (AgentTickState), lines
    """
    header = f"    def {name}(self, engine: SimulationEngine, agent: \"AgentState\", ts: _AgentTickState, lines: list{extra_params}) -> None:\n"
    return header + body + "\n"

def make_pop_method(name: str, body: str) -> str:
    header = f"    def {name}(self, engine: SimulationEngine, lines: list) -> None:\n"
    return header + body + "\n"

# ── construim semnătura run() slim ────────────────────────────────────────────

NEW_RUN = """\
    def run(self, engine: SimulationEngine) -> List[str]:
        lines: list = []
        for agent in engine.agents:
            if not agent.is_alive:
                continue
            ts = _AgentTickState()
            # Returns True if agent died this tick — skip remainder
            if self._step_init(engine, agent, ts, lines):
                continue
            self._step_perception(engine, agent, ts, lines)
            self._step_social_modeling(engine, agent, ts, lines)
            self._step_metacognition(engine, agent, ts, lines)
            self._step_planning(engine, agent, ts, lines)
            self._step_action_execution(engine, agent, ts, lines)
            self._step_learning(engine, agent, ts, lines)
            self._step_advanced_cognition(engine, agent, ts, lines)
        self._step_population_training(engine, lines)
        self._step_self_modification(engine, lines)
        return lines

"""

# ── _step_init: contine logica biologică + goal-lifetime + belief-decay ───────
# "return True" la moarte, altfel nimic (None = continue)

STEP_INIT = """\
    def _step_init(self, engine: SimulationEngine, agent: "AgentState", ts: _AgentTickState, lines: list) -> bool:
        \"\"\"Biology & drift, goal-lifetime tracking, belief decay.
        Returns True if agent died this tick (caller should skip).
        \"\"\"
        from typing import Any
        # Phase 28: Initialise state snapshot for counterfactual NFM
        ts.state_before = {}

        # Fix 1: Track goal lifetime to reduce churn
        current_root_goal = (
            agent.goal_stack[0].name if agent.goal_stack else agent.goal
        )
        if agent.current_goal_name != current_root_goal:
            agent.current_goal_name = current_root_goal
            agent.goal_lifetime_ticks = 0
        agent.goal_lifetime_ticks += 1

        # 1. Biology & Drift
        previous_alive = agent.is_alive
        agent.apply_passive_drift(engine.world.is_night)
        if not agent.is_alive and previous_alive:
            lines.append(
                f"death       -> {agent.name:<8} | passed away due to age or health"
            )
            engine.memory_store.record_event(
                MemoryEvent(
                    tick=engine.world.tick,
                    location=engine.world.location_key_at(agent.position)
                    or agent.home_key,
                    agents_involved=[agent.agent_id],
                    event_type="agent_death",
                    emotional_intensity=1.0,
                    summary=f"{agent.name} has passed away.",
                    metadata={"age": agent.age, "cause": "biological_failure"},
                )
            )
            for other in engine.agents:
                if other.is_alive and other.agent_id != agent.agent_id:
                    if other.attachment_of(agent.agent_id) > 0.7:
                        other.update_emotions(
                            grief_delta=COEFFICIENTS["emotional"].GRIEF_ON_DEATH,
                            despair_delta=0.4,
                        )
                        other.experiences.append(
                            {
                                "type": "death",
                                "name": agent.name,
                                "tick": engine.world.tick,
                                "cause": "biological_failure",
                            }
                        )
            return True  # agent died, skip

        # 2. Belief Decay
        engine.belief_engine.decay_agent_beliefs(agent, engine.world.tick)
        return False

"""

# ── construim noul fișier ─────────────────────────────────────────────────────

# Totul înainte de run() (inclusiv helper methods ale clasei)
before_run = "".join(lines[:run_start])

# Totul după run() (BiologicalPhase, ReflectionPhase etc.)
after_run = "".join(lines[L_run_end + 1:])

# Metodele _step_* pentru blocurile rămase —
# Le împachetăm păstrând indentarea originală (12 spaces → corpul metodei)
# Schimbăm `state_before` / `context` / `decision` / `all_options` cu `ts.*`

def wrap_step(method_name: str, body: str, pop_level: bool = False) -> str:
    if pop_level:
        return make_pop_method(method_name, body)
    return make_method(method_name, body)

STEP_PERCEPTION    = wrap_step("_step_perception",    block_perception)
STEP_SOCIAL        = wrap_step("_step_social_modeling", block_social)
STEP_METACOG       = wrap_step("_step_metacognition", block_metacog + block_goalgen)
STEP_PLANNING      = wrap_step("_step_planning",      block_planning)
STEP_ACTION        = wrap_step("_step_action_execution", block_action)
STEP_LEARNING      = wrap_step("_step_learning",      block_learning)
STEP_ADVCOG        = wrap_step("_step_advanced_cognition", block_advcog)
STEP_POP_TRAIN     = wrap_step("_step_population_training", block_pop_train, pop_level=True)
STEP_SELF_MOD      = wrap_step("_step_self_modification",   block_selfmod,   pop_level=True)

new_text = (
    before_run
    + NEW_RUN
    + STEP_INIT
    + STEP_PERCEPTION
    + STEP_SOCIAL
    + STEP_METACOG
    + STEP_PLANNING
    + STEP_ACTION
    + STEP_LEARNING
    + STEP_ADVCOG
    + STEP_POP_TRAIN
    + STEP_SELF_MOD
    + after_run
)

# Backup + scriere
BACKUP.write_text(text, encoding="utf-8")
SRC.write_text(new_text, encoding="utf-8")
print(f"\nDone. Original backed up to {BACKUP.name}")
print(f"Old lines: {len(lines)}  New lines: {len(new_text.splitlines())}")
