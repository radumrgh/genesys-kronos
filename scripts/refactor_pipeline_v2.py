"""
Refactorizare robustă a AgentCognitionPhase.run().

Strategie:
1. Restaurăm din backup (deja făcut)
2. Extragem run() ca text brut
3. Înlocuim variabilele partajate cu ts.* folosind word-boundary regex
4. Împărțim în _step_*() metode cu run() slim ca orchestrator
5. Verificăm AST înainte de scriere
"""

import re
import ast
from pathlib import Path

SRC = Path(r"c:\Users\radu\Downloads\genesys-world\village_sim\simulation\pipeline.py")
text = SRC.read_text(encoding="utf-8")
lines_orig = text.splitlines(keepends=True)

# ── 1. Găsim limitele run() ────────────────────────────────────────────────

def find_line_idx(pattern: str, start: int = 0) -> int:
    for i, ln in enumerate(lines_orig):
        if i < start: continue
        if pattern in ln: return i
    raise ValueError(f"Not found: {pattern!r}")

run_def   = find_line_idx("    def run(self, engine: SimulationEngine) -> List[str]:\n", 370)
run_end   = find_line_idx("        return lines\n", run_def)  # ultimul return lines din run()

# Asigurăm că run_end e cel al lui AgentCognitionPhase (nu al altor clase)
# Verificăm: după run_end ar trebui să urmeze o nouă clasă sau metodă de nivel 4-space
assert run_end < 1530, f"run_end prea departe: {run_end}"

# ── 2. Extragem corpul run() (fără signatura și return) ───────────────────

# Linia for-agent (primul for din run)
for_line = find_line_idx("        for agent in engine.agents:\n", run_def)
# Corpul for-agent (de la for_line+1 la run_end-1, indentat cu 12 spaces)
body_text = "".join(lines_orig[for_line + 1 : run_end])

# Înainte de for: liniile `lines = []`  și nimic altceva
preamble = "".join(lines_orig[run_def + 1 : for_line])  # doar `        lines = []\n`

# ── 3. Identificăm punctele de tăietură în body ───────────────────────────

body_lines = body_text.splitlines(keepends=True)

def find_in_body(pattern: str, start: int = 0) -> int:
    for i, ln in enumerate(body_lines):
        if i < start: continue
        if pattern in ln: return i
    raise ValueError(f"Not found in body: {pattern!r}")

# Blocurile (relativ la body_lines, 0-indexed)
CUT = {
    "perception":  find_in_body("# Phase 2: Sensory Field Generation"),
    "social":      find_in_body("# 3. Social Modeling"),
    "metacog":     find_in_body("# 4. Meta-Cognition & Strategy"),
    "planning":    find_in_body("# 6. Planning & Action"),
    "action":      find_in_body("# Phase 1/36: Capture state before action"),
    "learning":    find_in_body("# Phase 42a: Narrative identity"),
    "advcog":      find_in_body("# 9. Level 11: Advanced Cognition"),
    "pop_train":   find_in_body("# Phase 38: Concept formation"),
    "selfmod":     find_in_body("# Phase 5/34: Self-Modification"),
    "end":         len(body_lines),
}

def block(name_start: str, name_end: str) -> str:
    return "".join(body_lines[CUT[name_start] : CUT[name_end]])

B_init       = "".join(body_lines[0 : CUT["perception"]])
B_perception = block("perception", "social")
B_social     = block("social",     "metacog")
B_metacog    = block("metacog",    "planning")
B_planning   = block("planning",   "action")
B_action     = block("action",     "learning")
B_learning   = block("learning",   "advcog")
B_advcog     = block("advcog",     "pop_train")
B_pop_train  = block("pop_train",  "selfmod")
B_selfmod    = block("selfmod",    "end")

# ── 4. Substituim variabilele partajate cu ts.* ───────────────────────────
# Variabile care traversează limitele blocurilor:
SHARED = ["state_before", "state_after", "decision", "all_options",
          "context", "context_tags", "previous_goal"]

# Excludem token-uri care conțin aceste cuvinte dar nu sunt variabilele noastre
EXCLUSIONS = {
    "decision": ["decision_engine", "decision_source", "decision_context",
                 "planned_decision", "reactive_decision",
                 "\"decision_source\"", "'decision_source'"],
    "context":  ["context_tags", "DecisionContext", "decision_context",
                 "context_tags", "ContextOutcome"],
    "state_before": [],
    "state_after":  [],
    "all_options":  [],
    "context_tags": [],
    "previous_goal": [],
}

def sub_var(text: str, var: str) -> str:
    """Înlocuiește `var` cu `ts.var` folosind word-boundary, evitând excluderile."""
    exclusions = EXCLUSIONS.get(var, [])
    # Folosim un placeholder temporar pentru excluderi
    placeholders = {}
    for i, exc in enumerate(exclusions):
        ph = f"__EXCL_{i}_{var}__"
        text = text.replace(exc, ph)
        placeholders[ph] = exc
    # Înlocuim variabila cu ts.var
    text = re.sub(rf'\b{re.escape(var)}\b', f'ts.{var}', text)
    # Restaurăm excluderile
    for ph, exc in placeholders.items():
        text = text.replace(f'ts.{ph}', ph)  # dacă a înlocuit placeholder
        text = text.replace(ph, exc)
    return text

def sub_all(text: str) -> str:
    for var in SHARED:
        text = sub_var(text, var)
    return text

# _step_init tratează moartea: returnează True dacă agentul a murit
# B_init conține `continue` la moarte — îl înlocuim cu `return True`
def make_step_init(body: str) -> str:
    body = sub_all(body)
    # `continue` în contextul morții → `return True`
    body = body.replace("                continue\n", "                return True  # agent died\n", 1)
    header = "    def _step_init(self, engine: SimulationEngine, agent: \"AgentState\", ts: _AgentTickState, lines: list) -> bool:\n"
    header += "        \"\"\"Biology drift, goal-lifetime, belief decay. Returns True if agent died.\"\"\"\n"
    return header + body + "        return False\n\n"

def make_step(name: str, body: str, pop_level: bool = False) -> str:
    body = sub_all(body)
    if pop_level:
        hdr = f"    def {name}(self, engine: SimulationEngine, lines: list) -> None:\n"
    else:
        hdr = f"    def {name}(self, engine: SimulationEngine, agent: \"AgentState\", ts: _AgentTickState, lines: list) -> None:\n"
    return hdr + body + "\n"

NEW_METHODS = (
    make_step_init(B_init)
    + make_step("_step_perception",       B_perception)
    + make_step("_step_social_modeling",  B_social)
    + make_step("_step_metacognition",    B_metacog)
    + make_step("_step_planning",         B_planning)
    + make_step("_step_action_execution", B_action)
    + make_step("_step_learning",         B_learning)
    + make_step("_step_advanced_cognition", B_advcog)
    + make_step("_step_population_training", B_pop_train, pop_level=True)
    + make_step("_step_self_modification",   B_selfmod,   pop_level=True)
)

# ── 5. Noul run() slim ─────────────────────────────────────────────────────

NEW_RUN = """\
    def run(self, engine: SimulationEngine) -> List[str]:  # noqa: C901
        lines: list = []
        for agent in engine.agents:
            if not agent.is_alive:
                continue
            ts = _AgentTickState()
            if self._step_init(engine, agent, ts, lines):
                continue
            self._step_perception(engine, agent, ts, lines)
            self._step_social_modeling(engine, agent, ts, lines)
            self._step_metacognition(engine, agent, ts, lines)
            self._step_planning(engine, agent, ts, lines)
            if ts.decision is None:
                continue
            self._step_action_execution(engine, agent, ts, lines)
            self._step_learning(engine, agent, ts, lines)
            self._step_advanced_cognition(engine, agent, ts, lines)
        self._step_population_training(engine, lines)
        self._step_self_modification(engine, lines)
        return lines

"""

# ── 6. Reconstruim fișierul ────────────────────────────────────────────────

before_run = "".join(lines_orig[: run_def])
after_run  = "".join(lines_orig[run_end + 1 :])

new_text = before_run + NEW_RUN + NEW_METHODS + after_run

# ── 7. Verificăm AST ─────────────────────────────────────────────────────

try:
    ast.parse(new_text)
    print("AST OK")
except SyntaxError as e:
    print(f"SYNTAX ERROR: {e}")
    # Scriem în fișier temporar pentru debugging
    Path("pipeline_debug.py").write_text(new_text, encoding="utf-8")
    print("Saved to pipeline_debug.py for inspection")
    raise SystemExit(1)

# Backup + scriere
SRC.with_suffix(".py.bak2").write_text(
    SRC.read_text(encoding="utf-8"), encoding="utf-8"
)
SRC.write_text(new_text, encoding="utf-8")
print(f"Written. Lines: {len(lines_orig)} -> {len(new_text.splitlines())}")
